"""Export labelled runs as a LeRobot dataset in the team's MolmoAct2 format.

Each exported episode carries a subgoal and synchronized observations and actions.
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
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from autotune.learning.data.continuity import (
    MAX_GRIPPER, MAX_HOLD_GRIPPER_NS, MAX_JOINT_DEG, MAX_SAMPLE_NS, check_pause, stable_grip,
)
from autotune.paths import SHARDS
from autotune.robot.recording.frames import read_bgr
from autotune.robot.units import LEROBOT_NAMES, Units

FPS, SIZE = 30, 224
CAMERAS = {"observation.images.cam0": "frame_stand", "observation.images.cam1": "frame_wrist"}


def contiguous_runs(ticks: np.ndarray, t_ns: np.ndarray, fps: int = FPS) -> list[np.ndarray]:
    """Find uninterrupted motion spans. Only verified pauses may subsequently be removed."""
    if len(ticks) == 0:
        return []
    gaps = np.where(np.diff(t_ns[ticks]) > 1.5e9 / fps)[0] + 1
    return [run for run in np.split(ticks, gaps) if len(run)]


def read_frame(path: Path) -> np.ndarray:
    bgr = read_bgr(path)
    if bgr is None:
        raise FileNotFoundError(f"cannot read frame {path}")
    return bgr


def policy_image(bgr: np.ndarray) -> np.ndarray:
    """Whole view -> 224x224 RGB, as in training and rollout_molmo.policy_image."""
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA)


EXCLUDED_CONTROLLERS = {"reset"}  # scene resets are never training data


def same_demo(left: dict, right: dict) -> bool:
    """Only join ordered chunks of the very same verified corrective streak."""
    for seg in (left, right):
        if (seg.get("controller") != "astra" or not seg.get("training_eligible")
                or not seg.get("intent") or seg.get("demo_started_ns") is None):
            return False
    if any(left[k] != right[k] for k in ("demo_started_ns", "cycle", "subgoal")):
        return False
    # A single sequence can also contain multiple motion spans separated by holds.
    step = right["index"] - left["index"]
    return step in (0, 1) and right["demo_try"] - left["demo_try"] == step


def _continuous_groups(parts, times, motion_ids, feedback):
    """Group consecutive motion spans. Keep disconnected spans as separate episodes."""
    group = []
    for seg, ticks, info in parts:
        if group:
            prev, previous_ticks, _ = group[-1]
            if same_demo(prev, seg):
                a, b = previous_ticks[-1], ticks[0]
                if prev["index"] == seg["index"] and motion_ids[a] == motion_ids[b]:
                    # Missing frames in an active motion interval are not a thinking pause.
                    check = {"joined": False, "reason": "missing motion frames"}
                else:
                    check = check_pause(feedback, times[a], times[b])
                info["boundary"] = check
                if not check["joined"]:
                    print(f"Separate episode before segment {seg['index']}: {check['reason']}", flush=True)
            elif (prev.get("demo_started_ns") is not None and prev["demo_started_ns"] == seg.get("demo_started_ns")
                  and seg["index"] > prev["index"] + 1):
                info["boundary"] = {"joined": False, "reason": "excluded sequence"}
            if not info.get("boundary", {}).get("joined"):
                yield group
                group = []
        group.append((seg, ticks, info))
    if group:
        yield group


def _confirmed_groups(group):
    """A recovered approach must reach the reviewed end of its confirming motion without a cut."""
    ends = {seg["index"] for seg, ticks, _ in group
            if not seg.get("included_by_context") and seg.get("ticks") and ticks[-1] == seg["ticks"][1]}
    start = 0
    for i, (seg, _, _) in enumerate(group):
        if "confirmed_by" in seg and seg["confirmed_by"] not in ends:
            if start < i:
                yield group[start:i]
            start = i + 1
    if start < len(group):
        yield group[start:]


def episode_groups(parts, times, motion_ids, feedback):
    """Keep two-sided bridges and outcome-confirmed approaches only with their evidence."""
    # Feedback checks can introduce additional cuts after labeling. Only the last
    # part of a sequence can claim the review of its end state.
    last_tick = {s["demo_started_ns"]: ticks[-1] for s, ticks, _ in parts
                 if s.get("verdict_source") == "background" and s.get("demo_started_ns") is not None}
    continuous = _continuous_groups(parts, times, motion_ids, feedback)
    for group in (piece for span in continuous for piece in _confirmed_groups(span)):
        anchors = [i for i, (s, _, _) in enumerate(group) if not s.get("included_by_context")]
        if not anchors:
            continue
        first = next(i for i, (s, _, _) in enumerate(group)
                     if not s.get("included_by_context") or "confirmed_by" in s)
        if first > 0 or group[first][2].get("boundary", {}).get("joined"):
            group[first][2]["boundary"] = {"joined": False, "reason": "excluded discontinuous sequence"}
        end, ticks, _ = group[anchors[-1]]
        if ticks[-1] < last_tick.get(end.get("demo_started_ns"), ticks[-1]):
            if not end.get("object_progress") or (end.get("ticks") and end["ticks"][1] != ticks[-1]):
                print(f"Skipping episode ending at segment {end['index']}: no verified object progress before gap",
                      flush=True)
                continue
        yield group[first:anchors[-1] + 1]


def _sequence_groups(run, segments, segment_of_tick, z, feedback, demo_started_ns, controllers, only_success):
    """Original per-sequence filters for the legacy exporter."""
    parts = []
    for seg in segments:
        if not seg.get("training_eligible", True):
            continue
        if demo_started_ns is not None and seg.get("demo_started_ns") != demo_started_ns:
            continue
        verdict = seg.get("verdict") or {}
        # Intermediate chunks can achieve their intent before the full sub-goal is complete.
        source = seg.get("controller", "astra")
        outcome = verdict.get("sequence_success" if seg.get("intent") else "success")
        if seg.get("selection_reason") == "settled pinch confirmed by lift":
            lift = segments[seg["confirmed_by"]]
            if (not seg.get("ticks") or not lift.get("ticks")
                    or z["state_gripper"][seg["ticks"][0]] <= z["state_gripper"][seg["ticks"][1]]
                    or not stable_grip(feedback, seg["end_ns"], lift["end_ns"])):
                continue
        stopped = seg.get("selection_reason") == "verified in-place release"
        if stopped:
            release = segments[seg["index"] + 1]
            if (not stable_grip(feedback, seg["start_ns"], release["start_ns"])
                    or not release["ticks"] or z["state_gripper"][release["ticks"][1]]
                    <= z["state_gripper"][release["ticks"][0]]):
                print(f"Excluding segment {seg['index']}: grip or release unconfirmed", flush=True)
                continue
        contextual = (source == "astra" and seg.get("training_eligible") is True
                      and ("confirmed_by" in seg
                           or seg.get("selection_reason") in ("physical checks passed", "partial positioning")
                           or (seg.get("included_by_context") is True and (outcome is None or stopped))))
        ok = outcome is True or contextual
        if (only_success and not ok) or source not in controllers or source in EXCLUDED_CONTROLLERS:
            continue
        for part, ticks in enumerate(contiguous_runs(np.where(segment_of_tick == seg["index"])[0], z["t_ns"])):
            info = {"run": run.name, "segment": seg["index"], "part": part, "controller": source,
                    "subgoal": seg["subgoal"], "success": ok, "frames": int(len(ticks)),
                    "scene_effect": verdict.get("scene_effect"), "robot_result": seg["robot_result"]}
            if seg.get("intent"):
                info.update(intent=seg["intent"], sequence_success=outcome,
                            sequence_evidence=verdict.get("sequence_evidence"),
                            subgoal_complete=verdict["success"], demo_try=seg["demo_try"])
                if "selection_reason" in seg or contextual:
                    info["selection_reason"] = seg.get("selection_reason", "uncertain intermediate motion")
                    if "trajectory_check" in seg:
                        info["trajectory_check"] = seg["trajectory_check"]
                if seg.get("included_by_context"):
                    info["included_by_context"] = True
                if "confirmed_by" in seg:
                    info["confirmed_by"] = seg["confirmed_by"]
            if seg.get("call_id"):
                info["call_id"] = seg["call_id"]
            if seg.get("object_progress") and ticks[-1] == seg["ticks"][1]:
                info["object_progress"] = seg["object_progress"]
            parts.append((seg, ticks, info))

    for group in episode_groups(parts, z["t_ns"], z["segment"], feedback):
        end = group[-1][0]
        if end.get("selection_reason") == "reviewed transport before failed release":
            # The cut is valid only at the reviewed endpoint, with stable
            # grip throughout the carry and a measured opening afterwards.
            if (end["call_id"] != end["trajectory_check"]["call_id"]
                    or group[-1][1][-1] != end["ticks"][1]):
                continue
            release = segments[end["index"] + 1]
            if (not stable_grip(feedback, group[0][0]["start_ns"], end["end_ns"])
                    or not release.get("ticks") or z["state_gripper"][release["ticks"][1]]
                    <= z["state_gripper"][release["ticks"][0]]):
                continue
        yield group


def export(runs: list[Path], name: str, only_success: bool = False, min_ticks: int = 10,
           controllers: tuple[str, ...] = ("astra",), *, demo_started_ns: int | None = None,
           output_dir: Path = SHARDS, video_reviews: dict | None = None) -> Path:
    if video_reviews is not None:
        if controllers != ("astra",) or demo_started_ns is not None:
            raise ValueError("Full-video selections cannot be combined with sequence filters")
        if only_success:
            video_reviews = {name: [d for d in decisions if d["completed_by_robot"] is True]
                             for name, decisions in video_reviews.items()}
        if not any(d["clips"] for decisions in video_reviews.values() for d in decisions):
            raise SystemExit("No clips selected by Astra")
        min_ticks = 1  # Keep the exact reviewed ranges, including short cuts.
    if not runs:
        raise SystemExit("no runs given")
    for r in runs:
        if not (Path(r) / "clean" / "segments.json").exists():
            raise SystemExit(f"{r}: not labelled yet (run process_run / learning.data.label first)")
    root = output_dir / name
    if root.exists():
        raise SystemExit(f"{root} exists; choose another name")
    features = {k: dict(dtype="image", shape=(SIZE, SIZE, 3), names=["height", "width", "channels"]) for k in CAMERAS}
    features |= {k: dict(dtype="float32", shape=(6,), names=LEROBOT_NAMES) for k in ("observation.state", "action")}
    dataset = LeRobotDataset.create(f"local/{name}", FPS, features, root=root, robot_type="so101_follower",
                                    use_videos=False, image_writer_threads=3)
    provenance, sources = [], []
    recovered = {}
    columns = {"observation.state": [], "action": []}
    # clean.py already decoded each recording's jaw angles to opening fractions.
    # Encode all fractions with the deployment calibration, including legacy runs.
    units = Units.load()
    for run in (Path(r).resolve() for r in runs):
        with np.load(run / "clean" / "timeline.npz") as timeline:
            z = dict(timeline)
        segment_of_tick = np.load(run / "clean" / "segment_of_tick.npy")
        labels = json.loads((run / "clean" / "segments.json").read_text())
        segments = labels["segments"]
        if recovery := labels.get("clean", {}).get("joint_recovery"):
            recovered[run.name] = recovery
        if not len(z["t_ns"]):
            continue
        state = units.to_lerobot(z["state_joints"], z["state_gripper"]).astype(np.float32)
        action = units.to_lerobot(z["action_joints"], z["action_gripper"]).astype(np.float32)
        feedback = {}
        feedback_path = run / "clean" / "feedback.npz"
        if feedback_path.exists():
            with np.load(feedback_path) as samples:
                feedback = dict(samples)
        if video_reviews is None:
            groups = _sequence_groups(run, segments, segment_of_tick, z, feedback, demo_started_ns,
                                      controllers, only_success)
        else:
            from autotune.learning.data.video_export import video_groups
            groups = video_groups(run, video_reviews[run.name], segments, segment_of_tick, z, feedback)
        for group in groups:
            ticks = np.concatenate([indices for _, indices, _ in group])
            if len(ticks) < min_ticks:
                continue
            episode = len(provenance)
            offset = 0
            for _, indices, info in group:
                info.update(episode=episode, frame_start=offset)
                sources.append(info)
                offset += len(indices)
            # LeRobot assigns frame_index and timestamp consecutively until save_episode().
            # Keep each original observation/action pair, with no fabricated transition frames.
            last = group[-1][2]
            for i in ticks:
                frame = {"observation.state": state[i], "action": action[i], "task": last["subgoal"]}
                frame |= {k: policy_image(read_frame(run / str(z[col][i]))) for k, col in CAMERAS.items()}
                dataset.add_frame(frame)
            dataset.save_episode()
            columns["observation.state"].append(state[ticks])
            columns["action"].append(action[ticks])
            provenance.append({"episode": episode, "run": run.name, "controller": last["controller"],
                               "subgoal": last["subgoal"], "success": last["success"], "frames": len(ticks),
                               "segments": [info for _, _, info in group]})
            print(f"episode {episode}: {last['subgoal']} ({len(group)} spans, {len(ticks)} frames)", flush=True)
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
        **({"selection": "astra_video", "video_reviews": {
            run: [dict(cycle=d["cycle"], review=d["review"], completed_by_robot=d["completed_by_robot"],
                       summary=d["summary"]) for d in decisions] for run, decisions in video_reviews.items()
        }} if video_reviews is not None else {}),
        "source_runs": sorted({e["run"] for e in provenance}),
        **({"joint_recovery": recovered} if recovered else {}),
        "continuity": {"max_joint_deg": MAX_JOINT_DEG, "max_gripper_range": MAX_GRIPPER,
                       "max_sample_gap_s": MAX_SAMPLE_NS / 1e9,
                       "max_hold_gripper_gap_s": MAX_HOLD_GRIPPER_NS / 1e9},
        "segments": [{k: e[k] for k in ("episode", "run", "segment", "part", "controller", "subgoal", "success",
                                        "frames", "intent", "sequence_success", "subgoal_complete", "demo_try",
                                        "frame_start", "tick_start", "tick_end", "video_evidence",
                                        "boundary", "call_id", "included_by_context", "confirmed_by",
                                        "selection_reason", "trajectory_check", "object_progress") if k in e}
                     for e in sources]}, indent=2))
    print(f"wrote {len(provenance)} episodes to {root}")
    return root


def save_demo(run: Path, cycle: int, started_ns: int) -> Path | None:
    """Publish a complete, immutable shard after the cycle's reviews finish."""
    from autotune.learning.data.label import label

    name = f"{run.name}-cycle{cycle:03d}"
    dest = SHARDS / name
    if (dest / "manifest.json").exists():
        return dest
    result = label(run, judge=False)
    selected = [s for s in result["segments"] if s.get("training_eligible") and s["demo_started_ns"] == started_ns]
    if not selected:
        print(f"[cycle {cycle}] no clean Astra sequence to export", flush=True)
        return None
    if any(not s["n_ticks"] for s in selected):
        print(f"[cycle {cycle}] incomplete recording of the successful sequences, keeping raw logs", flush=True)
        return None
    SHARDS.mkdir(parents=True, exist_ok=True)
    # The sync job scans shards/*/manifest.json. Keep staging one level deeper.
    with tempfile.TemporaryDirectory(dir=SHARDS) as staging:
        try:
            shard = export([run], name, only_success=True, min_ticks=1,
                           demo_started_ns=started_ns, output_dir=Path(staging))
        except SystemExit as exc:
            raise RuntimeError(f"could not export cycle {cycle}: {exc}") from exc
        shard.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--only-success", action="store_true", help="Only segments the verifier judged successful")
    parser.add_argument("--min-ticks", type=int, default=10)
    parser.add_argument("--controllers", default="astra", help="Comma list of controllers to include (default: astra)")
    parser.add_argument("--no-video-review", action="store_true", help="Use legacy per-sequence labels")
    a = parser.parse_args()
    from autotune.learning.data.video_export import review, use_video_review

    controllers = tuple(c.strip() for c in a.controllers.split(","))
    decisions = None
    if use_video_review(a.runs, controllers, not a.no_video_review):
        decisions = {r.name: review(r, cached_only=True)["demonstrations"] for r in a.runs}
    export(a.runs, a.name, a.only_success, a.min_ticks, controllers, video_reviews=decisions)
