"""Build the labeled MolmoAct2 LeRobot dataset from the raw diverse demos."""
import argparse
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from molmo_capture import FPS, SIZE, aligned_indices, episode_folder, episode_indices, joint_scale, read_views
from prepare_molmo_demos import image, rows

DATA = Path(__file__).resolve().parents[1] / "data"
NAME = "molmo_diverse_demos"
CAMERAS = ("observation.images.cam0", "observation.images.cam1")


def export_episode(dataset, source_dir, index, task, names, length):
    folder = source_dir / "originals" / f"episode_{index:06d}"
    session = json.loads((source_dir / "sessions" / f"episode_{index:06d}.json").read_text())
    if session["joint_names"] != names or session["units"] != "lerobot_m100_100_gripper_0_100":
        raise ValueError(f"Unexpected joint order or units for episode {index}")
    scale = joint_scale(names, session["calibrations"]["follower"])
    samples = rows(folder / "samples.jsonl")
    wrist = rows(folder / "wrist/frames.jsonl")
    if [s["frame_index"] for s in samples] != list(range(length)):
        raise ValueError(f"Sample indices differ from the recorded frames in episode {index}")
    observation, command, camera = [
        np.array([r[key] for r in records], dtype=np.int64)
        for records, key in ((samples, "observation_receipt_ns"), (samples, "command_start_ns"), (wrist, "receipt_ns"))
    ]
    oi, ai, wi = aligned_indices(observation, command, camera)
    values = {}
    for key, indices in (("state", oi), ("action", ai)):
        array = np.array([s[key] for s in samples])
        if array.shape != (length, len(names)) or not np.isfinite(array).all():
            raise ValueError(f"Invalid {key} in episode {index}")
        values[key] = (array[indices] * scale).astype(np.float32)
    for n in range(len(oi)):
        dataset.add_frame({"task": task, "observation.state": values["state"][n], "action": values["action"][n],
                           CAMERAS[0]: image(folder / "stand" / f"frame_{oi[n]:06d}.png"),
                           CAMERAS[1]: image(folder / "wrist" / wrist[wi[n]]["file"])})
    dataset.save_episode()
    return values


def export_compact(dataset, folder, task, names):
    with np.load(folder / "joints.npz") as joints:
        if joints["names"].tolist() != names:
            raise ValueError(f"Joint order changed in {folder}")
        values = {key: joints[key] for key in ("state", "action")}
    length = len(values["state"])
    if not length or not all(v.shape == (length, len(names)) and np.isfinite(v).all() for v in values.values()):
        raise ValueError(f"Invalid joint data in {folder}")
    for i, (stand, wrist) in zip(range(length), read_views(folder), strict=True):
        dataset.add_frame({"task": task, "observation.state": values["state"][i], "action": values["action"][i],
                           CAMERAS[0]: stand, CAMERAS[1]: wrist})
    dataset.save_episode()
    return values


def build(root, data_dir=DATA):
    source_dir = data_dir / "diverse_demos"
    indices = episode_indices(source_dir)
    manifest = source_dir / "meta/episodes.jsonl"
    episodes = rows(manifest) if manifest.exists() else []
    labels = json.loads((data_dir / "demo_labels/diverse_demos.json").read_text())
    lengths = {e["episode_index"]: e["length"] for e in episodes}
    if set(labels) != {str(i) for i in indices} or not all(isinstance(t, str) and t.strip() for t in labels.values()):
        raise ValueError("Every recorded episode must have one nonempty label")
    groups = defaultdict(list)
    for i in indices:
        groups[labels[str(i)]].append(i)
    # LeRobot's eval_split=0.2 holds out the last ceil(20%) episodes of each task.
    rng = np.random.default_rng(42)
    holdout = set()
    for group in groups.values():
        holdout.update(rng.permutation(group)[:math.ceil(len(group) * 0.2)].tolist())
    if len(holdout) == len(indices):
        raise ValueError("The training split is empty. Record at least two demos with the same task label.")
    order = sorted(set(indices) - holdout) + sorted(holdout)
    if episodes:
        names = json.loads((source_dir / "meta/info.json").read_text())["features"]["observation.state"]["names"]
    else:
        with np.load(episode_folder(source_dir, indices[0]) / "joints.npz") as joints:
            names = joints["names"].tolist()
    features = {key: dict(dtype="image", shape=(SIZE, SIZE, 3), names=["height", "width", "channels"])
                for key in CAMERAS}
    features.update({key: dict(dtype="float32", shape=(len(names),), names=names)
                     for key in ("observation.state", "action")})
    dataset = LeRobotDataset.create(f"local/{NAME}", FPS, features, root=root, robot_type="so101_follower",
                                    use_videos=False, image_writer_threads=3)
    train = defaultdict(list)
    report = []
    for dest, source in enumerate(order):
        task = labels[str(source)]
        if source in lengths:
            values = export_episode(dataset, source_dir, source, task, names, lengths[source])
        else:
            values = export_compact(dataset, episode_folder(source_dir, source), task, names)
        if source not in holdout:
            for key, values_for_key in values.items():
                train[key].append(values_for_key)
        report.append(dict(episode=dest, source_episode=source, task=task, frames=len(values["state"]),
                           split="validation" if source in holdout else "train"))
        print(f"Exported episode {dest + 1}/{len(order)} (source {source})", flush=True)
    dataset.finalize()
    norm = {}
    for key, sequences in train.items():
        x = np.concatenate(sequences)
        stats = dict(mean=x.mean(0), std=x.std(0), min=x.min(0), max=x.max(0),
                     q01=np.quantile(x, 0.01, axis=0), q99=np.quantile(x, 0.99, axis=0))
        norm[key + "_stats"] = {k: v.tolist() for k, v in stats.items()}
    (root / "train_norm.json").write_text(json.dumps({"metadata_by_tag": {NAME: norm}}, indent=2))
    (root / "audit.json").write_text(json.dumps(dict(episodes=report, eval_split=0.2, fps=FPS,
        cameras=["stand", "wrist"], units="midpoint degrees; gripper percent"), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    data = parser.parse_args().data_dir.expanduser().resolve()
    destination = data / NAME
    if destination.exists():
        raise SystemExit(f"Dataset already exists: {destination}")
    with tempfile.TemporaryDirectory(dir=data) as staging:
        root = Path(staging) / NAME
        build(root, data)
        root.rename(destination)
    print(destination)
