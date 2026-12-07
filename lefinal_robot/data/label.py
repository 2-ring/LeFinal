"""Layer 3: segment a cleaned run by sub-goal and label each segment's outcome.

Segments come straight from the harness: every action_sequence call carries the
sub-goal Astra stated and its exact start/end times (tools.jsonl). Each cleaned tick
(layer 2) is assigned to the sub-goal executing at that moment.

Outcome: a verifier model is shown the stand and wrist frames just before and just
after the segment and asked whether the sub-goal succeeded and what changed in the
scene. The gripper's reported outcome is passed along as evidence.

Output: <run>/clean/segments.json
Usage: .venv/bin/python -m lefinal_robot.data.label <run folder> [--no-verify]
"""

from __future__ import annotations

import base64
import bisect
import json
import re
import sys
from pathlib import Path

import numpy as np

from lefinal_robot.data.clean import clean, load_jsonl
from lefinal_robot.paths import openai_api_key

VERIFIER_MODEL = "gpt-6.2-astra"
VERIFY_PROMPT = """You are verifying one step of a robot manipulation episode (SO-101 arm, parallel gripper).
The overall task was: {task}
The step's sub-goal was: "{subgoal}"
Robot-reported result of the step: {robot_result}
Images: stand camera and wrist camera BEFORE the step, then stand and wrist AFTER it.
Answer in JSON with keys:
  "success": true or false, whether the sub-goal was achieved,
  "evidence": one sentence on what in the images shows it,
  "scene_effect": one sentence on what changed in the scene other than the arm (e.g. "block nudged ~2 cm left", "none").
"""


def _image(run: Path, rel: str) -> dict:
    data = base64.b64encode((run / rel).read_bytes()).decode()
    return {"type": "input_image", "image_url": f"data:image/jpeg;base64,{data}", "detail": "low"}


def nearest_frame(frames: list[dict], camera: str, t_ns: int, before: bool) -> str | None:
    cam = [f for f in frames if f["camera"] == camera]
    times = [f["t_ns"] for f in cam]
    i = bisect.bisect_right(times, t_ns) - 1 if before else bisect.bisect_left(times, t_ns)
    return cam[i]["file"] if 0 <= i < len(cam) else None


def robot_result_summary(text: str) -> str:
    """The parts of RUA's result text that matter for judging: outcomes and gripper stops."""
    bits = re.findall(r"(stopped_short|completed|limited|Stopped at [^\"\\.;]*|Reached [0-9.]+ rad)", text)
    return "; ".join(dict.fromkeys(bits)) or "no detail"


def label(run: Path, verify: bool = True) -> dict:
    report = clean(run)
    z = np.load(run / "clean" / "timeline.npz")
    meta = json.loads((run / "meta.json").read_text())
    frames = load_jsonl(run / "frames.jsonl")
    calls = [r for r in load_jsonl(run / "tools.jsonl")
             if r["name"] == "action_sequence" and r.get("started_ns") and r.get("finished_ns")]
    segments, assigned = [], np.full(len(z["t_ns"]), -1)
    for k, call in enumerate(calls):
        a, b = call["started_ns"], call["finished_ns"]
        ticks = np.where((z["t_ns"] >= a) & (z["t_ns"] <= b))[0]
        assigned[ticks] = k
        segments.append({"index": k, "subgoal": call.get("subgoal") or "(unlabelled)",
                         "start_ns": a, "end_ns": b, "seconds": round((b - a) / 1e9, 2),
                         "ticks": [int(ticks[0]), int(ticks[-1])] if len(ticks) else None,
                         "n_ticks": int(len(ticks)), "robot_result": robot_result_summary(call["text"]),
                         "is_error": call["is_error"]})
    if verify:
        from openai import OpenAI
        client = OpenAI(api_key=openai_api_key())
        for seg in segments:
            files = [nearest_frame(frames, c, seg["start_ns"], True) for c in ("stand", "wrist")] + \
                    [nearest_frame(frames, c, seg["end_ns"] + int(3e8), False) for c in ("stand", "wrist")]
            if any(f is None for f in files):
                seg["verdict"] = {"error": "missing frames"}; continue
            prompt = VERIFY_PROMPT.format(task=meta["task"], subgoal=seg["subgoal"], robot_result=seg["robot_result"])
            response = client.responses.create(
                model=VERIFIER_MODEL, reasoning={"effort": "low"}, store=False,
                text={"format": {"type": "json_object"}},
                input=[{"role": "user", "content": [{"type": "input_text", "text": prompt},
                                                    *[_image(run, f) for f in files]]}])
            try:
                seg["verdict"] = json.loads(response.output_text)
            except json.JSONDecodeError:
                seg["verdict"] = {"error": "unparseable", "raw": response.output_text}
            seg["verdict_files"] = files
            ok = seg["verdict"].get("success")
            print(f"[{seg['index']}] {'OK  ' if ok else 'FAIL'} {seg['subgoal']} — {seg['verdict'].get('scene_effect', '')}", flush=True)
    out = {"task": meta["task"], "clean": report, "segments": segments,
           "unassigned_ticks": int((assigned < 0).sum())}
    np.save(run / "clean" / "segment_of_tick.npy", assigned)
    (run / "clean" / "segments.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    result = label(Path(sys.argv[1]), verify="--no-verify" not in sys.argv)
    print(json.dumps({k: v for k, v in result.items() if k != "segments"}, indent=2))
