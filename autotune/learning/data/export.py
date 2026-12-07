"""Export labelled runs as a LeRobot dataset in the team's MolmoAct2 format.

Each sub-goal segment becomes one LeRobot episode whose task is the sub-goal text, in the
format of scripts/prepare_diverse_molmo.py:
  observation.images.cam0 = stand, cam1 = wrist: 224x224 RGB, whole view, INTER_AREA
  observation.state / action: 5 joints in LeRobot midpoint degrees + gripper percent, 30 fps
Also writes train_norm.json (per-feature stats, the trainer's normalisation input),
segments.json (provenance and verdict per episode) and manifest.json (the shard's id, filters,
source runs and segments) so the shard can be synced to the trainer as one unit.

Which segments: by default only Astra demonstrations ("astra"); VLA attempts are tagged and can be
added with controllers=("astra", "vla"); scene resets (controller "reset") are never exported.

Usage: .venv/bin/python -m autotune.learning.data.export --name NAME [--only-success] [--controllers astra,vla] RUN [RUN ...]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from autotune.paths import SHARDS
from autotune.robot.units import LEROBOT_NAMES, Units

FPS, SIZE = 30, 224
CAMERAS = {"observation.images.cam0": "frame_stand", "observation.images.cam1": "frame_wrist"}


def contiguous_runs(ticks: np.ndarray, t_ns: np.ndarray, fps: int = FPS) -> list[np.ndarray]:
    """Split tick indices wherever consecutive ticks are more than one frame period apart (a dropped
    hold inside the segment), so no exported 30 fps episode glues across a gap."""
    if len(ticks) == 0:
        return []
    gaps = np.where(np.diff(t_ns[ticks]) > 1.5e9 / fps)[0] + 1
    return [run for run in np.split(ticks, gaps) if len(run)]


def read_frame(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"cannot read frame {path}")
    return bgr


def policy_image(bgr: np.ndarray) -> np.ndarray:
    """Whole view -> 224x224 RGB, as in training and rollout_molmo.policy_image."""
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA)


EXCLUDED_CONTROLLERS = {"reset"}  # scene resets are never training data


def export(runs: list[Path], name: str, only_success: bool = False, min_ticks: int = 10,
           controllers: tuple[str, ...] = ("astra",)) -> Path:
    if not runs:
        raise SystemExit("no runs given")
    for r in runs:
        if not (Path(r) / "clean" / "segments.json").exists():
            raise SystemExit(f"{r}: not labelled yet (run process_run / learning.data.label first)")
    root = SHARDS / name
    if root.exists():
        raise SystemExit(f"{root} exists; choose another name")
    units = Units.load()
    features = {k: dict(dtype="image", shape=(SIZE, SIZE, 3), names=["height", "width", "channels"]) for k in CAMERAS}
    features |= {k: dict(dtype="float32", shape=(6,), names=LEROBOT_NAMES) for k in ("observation.state", "action")}
    dataset = LeRobotDataset.create(f"local/{name}", FPS, features, root=root, robot_type="so101_follower",
                                    use_videos=False, image_writer_threads=3)
    provenance, columns = [], {"observation.state": [], "action": []}
    for run in (Path(r).resolve() for r in runs):
        z = np.load(run / "clean" / "timeline.npz")
        segment_of_tick = np.load(run / "clean" / "segment_of_tick.npy")
        segments = json.loads((run / "clean" / "segments.json").read_text())["segments"]
        state = units.to_lerobot(z["state_joints"], z["state_gripper"]).astype(np.float32)
        action = units.to_lerobot(z["action_joints"], z["action_gripper"]).astype(np.float32)
        for seg in segments:
            verdict = seg.get("verdict") or {}
            ok = verdict.get("success") is True
            source = seg.get("controller", "astra")
            if (only_success and not ok) or source not in controllers or source in EXCLUDED_CONTROLLERS:
                continue
            for part, ticks in enumerate(contiguous_runs(np.where(segment_of_tick == seg["index"])[0], z["t_ns"])):
                if len(ticks) < min_ticks:
                    continue
                for i in ticks:
                    frame = {"observation.state": state[i], "action": action[i], "task": seg["subgoal"]}
                    frame |= {k: policy_image(read_frame(run / str(z[col][i]))) for k, col in CAMERAS.items()}
                    dataset.add_frame(frame)
                dataset.save_episode()
                columns["observation.state"].append(state[ticks]); columns["action"].append(action[ticks])
                provenance.append({"episode": len(provenance), "run": run.name, "segment": seg["index"], "part": part,
                                   "controller": source, "subgoal": seg["subgoal"], "success": ok,
                                   "frames": int(len(ticks)), "scene_effect": verdict.get("scene_effect"),
                                   "robot_result": seg["robot_result"]})
                print(f"episode {len(provenance) - 1}: {'OK  ' if ok else 'FAIL'} {seg['subgoal']}"
                      f"{f' (part {part + 1})' if part else ''} ({len(ticks)} frames)", flush=True)
    dataset.finalize()
    if not provenance:
        raise SystemExit(f"no segments matched the filters; {root} has no episodes")
    stats = {}
    for key, chunks in columns.items():
        x = np.concatenate(chunks)
        stats[key + "_stats"] = {k: v.tolist() for k, v in dict(
            mean=x.mean(0), std=x.std(0), min=x.min(0), max=x.max(0),
            q01=np.quantile(x, 0.01, axis=0), q99=np.quantile(x, 0.99, axis=0)).items()}
    (root / "train_norm.json").write_text(json.dumps({"metadata_by_tag": {name: stats}}, indent=2))
    (root / "segments.json").write_text(json.dumps({"fps": FPS, "units": "midpoint degrees; gripper percent",
                                                    "cameras": {"cam0": "stand", "cam1": "wrist"},
                                                    "episodes": provenance}, indent=2))
    (root / "manifest.json").write_text(json.dumps({
        "shard": name, "created": datetime.now().isoformat(timespec="seconds"), "format": "lerobot",
        "robot_type": "so101_follower", "fps": FPS, "episodes": len(provenance),
        "frames": sum(e["frames"] for e in provenance),
        "filters": {"controllers": list(controllers), "only_success": only_success, "min_ticks": min_ticks,
                    "excluded_controllers": sorted(EXCLUDED_CONTROLLERS)},
        "source_runs": sorted({e["run"] for e in provenance}),
        "segments": [{k: e[k] for k in ("episode", "run", "segment", "part", "controller", "subgoal", "success", "frames")}
                     for e in provenance]}, indent=2))
    print(f"wrote {len(provenance)} episodes to {root}")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--only-success", action="store_true", help="Only segments the verifier judged successful")
    parser.add_argument("--min-ticks", type=int, default=10)
    parser.add_argument("--controllers", default="astra", help="Comma list of controllers to include (default: astra)")
    a = parser.parse_args()
    export(a.runs, a.name, a.only_success, a.min_ticks, tuple(c.strip() for c in a.controllers.split(",")))
