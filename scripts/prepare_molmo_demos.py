"""Rebuild the setup-2 demonstrations on the deployment's 30 Hz clock."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@lru_cache(maxsize=8)
def image(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Missing frame {path}")
    return cv2.cvtColor(cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.project / "data"
    archive = data / "so101/pick_place_setup2/originals"
    manifest = json.loads((data / "setup2_training/episodes/manifest.json").read_text())
    names = manifest["joint_names"]
    hardware = json.loads((data / "robot_runs/20261203T150112.402779Z-c602be74/metadata.json").read_text())["hardware"]
    assert hardware["units"] == "lerobot_m100_100_gripper_0_100"
    motors = [hardware["calibration"][name.removesuffix(".pos")] for name in names]
    assert not any(m["drive_mode"] for m in motors)
    spans = np.array([m["range_max"] - m["range_min"] for m in motors])
    scale = spans * 360 / (4095 * 200)
    scale[-1] = 1
    holdout = sorted(np.random.default_rng(42).permutation(20)[:4].tolist())
    order = [i for i in range(20) if i not in holdout] + holdout
    cameras = ["observation.images.cam0", "observation.images.cam1"]
    features = {k: dict(dtype="image", shape=(224, 224, 3), names=["height", "width", "channels"]) for k in cameras}
    features.update({k: dict(dtype="float32", shape=(6,), names=names) for k in ("observation.state", "action")})
    ds = LeRobotDataset.create("local/molmo_setup2", 30, features, root=args.output,
                               robot_type="so101_follower", use_videos=False, image_writer_threads=3)
    report = []
    train_values = {"state": [], "action": []}
    for dest, i in enumerate(order):
        entry = manifest["episodes"][i]
        p = archive / entry["original"]
        assert entry["index"] == i and (p / "accepted").exists()
        samples = rows(p / "samples.jsonl")
        wrist = rows(p / "wrist/frames.jsonl")
        obs, cmd, wt = [np.array([r[key] for r in records]) for records, key in
                        [(samples, "observation_receipt_ns"), (samples, "command_start_ns"), (wrist, "receipt_ns")]]
        assert all(np.all(np.diff(t) > 0) for t in (obs, cmd, wt))
        start = max(obs[0], cmd[0], wt[0]) + (600_000_000 if i == 6 else 0)
        grid = start + np.rint(np.arange((min(obs[-1], wt[-1]) - start) * 30 // 10**9 + 1) * 1e9 / 30).astype("int64")
        oi, ai, wi = [np.searchsorted(t, grid, side="right") - 1 for t in (obs, cmd, wt)]
        # Compare recorded state to the discrete tick lattice of this follower.
        st, ac = [np.array([r[k] for r in samples]) for k in ("state", "action")]
        ticks = st.copy()
        ticks[:, :5] = (st[:, :5] + 100) * spans[:5] / 200
        ticks[:, 5] = st[:, 5] * spans[5] / 100
        err = float(np.abs(ticks - np.rint(ticks)).max())
        assert err < 0.001 and np.isfinite(ac).all()
        assert np.all(np.abs(ac[:, :5]) <= 100.001) and np.all((ac[:, 5] >= 0) & (ac[:, 5] <= 100))
        states, actions = (st[oi] * scale).astype("float32"), (ac[ai] * scale).astype("float32")
        for n in range(len(grid)):
            ds.add_frame({"task": manifest["task"], "observation.state": states[n], "action": actions[n],
                          cameras[0]: image(p / "stand" / f"frame_{samples[oi[n]]['frame_index']:06}.png"),
                          cameras[1]: image(p / "wrist" / wrist[wi[n]]["file"])})
        ds.save_episode()
        if dest < 16:
            train_values["state"].append(states)
            train_values["action"].append(actions)
        report.append(dict(source=i, episode=dest, split="train" if dest < 16 else "validation", frames=len(grid),
                           state_tick_error=err, obs_hz=1e9/np.median(np.diff(obs)), wrist_hz=1e9/np.median(np.diff(wt)),
                           stand_receipt_age_max_ms=float(max(grid-obs[oi])/1e6),
                           wrist_receipt_age_max_ms=float(max(grid-wt[wi])/1e6)))
        print(report[-1], flush=True)
    ds.finalize()
    meta = {}
    for key, sequences in train_values.items():
        x = np.concatenate(sequences)
        meta[key + "_stats"] = {k: a.tolist() for k,a in dict(mean=x.mean(0), std=x.std(0), min=x.min(0),
                               max=x.max(0), q01=np.quantile(x,.01,axis=0), q99=np.quantile(x,.99,axis=0)).items()}
    (args.output / "train_norm.json").write_text(json.dumps({"metadata_by_tag":{"setup2":meta}}, indent=2))
    (args.output / "audit.json").write_text(json.dumps(dict(episodes=report, calibration=hardware["calibration"],
                  source_units=hardware["units"], target_units="midpoint degrees; gripper percent", fps=30), indent=2))


if __name__ == "__main__":
    main()
