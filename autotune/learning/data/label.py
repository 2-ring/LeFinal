"""Layer 3: segment a cleaned run by sub-goal and label each segment's outcome.

Segments come straight from the controllers: every Astra action_sequence and every VLA stream
is logged in tools.jsonl with its controller, sub-goal and exact start/end time. Each cleaned
tick (layer 2) is assigned to the segment executing at that moment.

Outcome: autotune.judging.verifier judges each segment from the recorded stand and wrist frames
just before and just after it, with the robot's own report (e.g. the gripper stopping short)
as evidence.

Output: <run>/clean/segments.json and clean/segment_of_tick.npy
Usage: .venv/bin/python -m autotune.learning.data.label <run folder> [--no-verify]
"""

from __future__ import annotations

import bisect
import json
import re
import sys
from pathlib import Path

import numpy as np

from autotune.learning.data.clean import clean, load_jsonl
from autotune.judging.verifier import verify

SEGMENT_ACTIONS = ("action_sequence", "vla_stream")  # tools.jsonl names that move the arm toward a sub-goal
SETTLE_NS = int(3e8)  # "after" frames are taken this long after the segment ends


def nearest_frame(frames: list[dict], camera: str, t_ns: int, before: bool) -> str | None:
    cam = [f for f in frames if f["camera"] == camera]
    times = [f["t_ns"] for f in cam]
    i = bisect.bisect_right(times, t_ns) - 1 if before else bisect.bisect_left(times, t_ns)
    return cam[i]["file"] if 0 <= i < len(cam) else None


def robot_result_summary(text: str) -> str:
    """The parts of a controller's result text that matter for judging: outcomes and gripper stops."""
    bits = re.findall(r"(stopped_short|completed|limited|Stopped at [^\"\\.;]*|Reached [0-9.]+ rad)", text)
    return "; ".join(dict.fromkeys(bits)) or text[:200] or "no detail"


def label(run: Path, judge: bool = True) -> dict:
    report = clean(run)
    z = np.load(run / "clean" / "timeline.npz")
    meta = json.loads((run / "meta.json").read_text())
    frames = load_jsonl(run / "frames.jsonl")
    actions = [r for r in load_jsonl(run / "tools.jsonl")
               if r["name"] in SEGMENT_ACTIONS and r.get("started_ns") and r.get("finished_ns")]
    segments, assigned, overlapping = [], np.full(len(z["t_ns"]), -1), 0
    for k, action in enumerate(actions):
        a, b = action["started_ns"], action["finished_ns"]
        ticks = np.where((z["t_ns"] >= a) & (z["t_ns"] <= b))[0]
        overlapping += int((assigned[ticks] >= 0).sum())
        ticks = ticks[assigned[ticks] < 0]  # a tick belongs to the first segment whose span covers it
        assigned[ticks] = k
        segments.append({"index": k, "controller": action.get("controller", "astra"),
                         "subgoal": action.get("subgoal") or "(unlabelled)",
                         "start_ns": a, "end_ns": b, "seconds": round((b - a) / 1e9, 2),
                         "ticks": [int(ticks[0]), int(ticks[-1])] if len(ticks) else None,
                         "n_ticks": int(len(ticks)), "robot_result": robot_result_summary(action["text"]),
                         "is_error": action["is_error"]})
    live = [a for a in load_jsonl(run / "attempts.jsonl")] if (run / "attempts.jsonl").exists() else []
    # An attempt is one sub-goal: every segment of the same controller inside an attempt's time span
    # inherits the verdict judged live for that attempt (geometric where defined), instead of being re-judged.
    for seg in segments:
        for a in live:
            if (a.get("controller") == seg["controller"] and (a.get("verdict") or {}).get("success") is not None
                    and a.get("started_ns", 0) - 1e8 <= seg["start_ns"] <= a.get("finished_ns", 0) + 1e8):
                seg["verdict"], seg["verdict_source"] = a["verdict"], "live"
    if judge:
        for seg in segments:
            if seg.get("verdict_source") == "live":
                continue
            before = {c: nearest_frame(frames, c, seg["start_ns"], True) for c in ("stand", "wrist")}
            after = {c: nearest_frame(frames, c, seg["end_ns"] + SETTLE_NS, False) for c in ("stand", "wrist")}
            cameras = [c for c in before if before[c] and after[c]]
            verdict = verify(seg["subgoal"], {c: (run / before[c]).read_bytes() for c in cameras},
                             {c: (run / after[c]).read_bytes() for c in cameras},
                             robot_result=seg["robot_result"], task=meta["task"])
            seg["verdict"] = verdict.to_dict()
            seg["verdict_files"] = {"before": before, "after": after}
            print(f"[{seg['index']}] {seg['controller']:5s} {'OK  ' if verdict.success else 'FAIL'} "
                  f"{seg['subgoal']} — {verdict.scene_effect}", flush=True)
    out = {"task": meta["task"], "clean": report, "segments": segments,
           "unassigned_ticks": int((assigned < 0).sum()), "overlapping_ticks": overlapping}
    np.save(run / "clean" / "segment_of_tick.npy", assigned)
    (run / "clean" / "segments.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    result = label(Path(sys.argv[1]), judge="--no-verify" not in sys.argv)
    print(json.dumps({k: v for k, v in result.items() if k != "segments"}, indent=2))
