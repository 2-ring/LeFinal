"""Recheck recorded Astra intents with the live verifier, without changing run or training data.

    .venv/bin/python -m autotune.judging.rejudge RUN OUTPUT.jsonl

Sends the two original camera views before and after each attempt to the configured
judge. Use a new output file for each experiment. Never include old verdicts in the prompt.
"""

import argparse
import json
from pathlib import Path

from autotune.judging.sequences import sequence_views
from autotune.robot.recording.frames import frame_bytes
from autotune.judging.verifier import MODEL, verify
from autotune.learning.data.astra_replay import NS, chunks
from autotune.learning.data.clean import load_jsonl
from autotune.learning.data.label import nearest_frame
from autotune.loop.attempt import SETTLE_S


def evaluate(run, output):
    task = json.loads((run / "meta.json").read_text())["task"]
    frames = load_jsonl(run / "frames.jsonl")
    times = {r["file"]: r["t_ns"] for r in frames}

    def views(t, before):
        files = {c: nearest_frame(frames, c, t, before) for c in ("stand", "wrist")}
        for camera, name in files.items():
            if not name or abs(times[name] - t) > NS // 5:
                raise ValueError(f"No nearby {camera} frame at {t}")
        return files, {c: frame_bytes(run / name) for c, name in files.items()}

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        for i, clip in enumerate(chunks(run, full=True), 1):
            a = clip.attempt
            intent = (a.get("details") or {}).get("intent")
            if not intent or intent != (clip.action.get("data") or {}).get("intent"):
                raise ValueError(f"Missing or mismatched pre-motion intent for chunk {i}")
            if clip.action["data"].get("demo_started_ns"):
                before_files, after_files = sequence_views(run, clip.action)
                before, after = [{c: frame_bytes(run / name) for c, name in files.items()}
                                 for files in (before_files, after_files)]
            else:
                before_files, before = views(a["started_ns"], True)
                after_files, after = views(a["finished_ns"] + round(SETTLE_S * NS), False)
            verdict = verify(a["goal"], before, after, task=task, robot_result=a["report"], intent=intent)
            if verdict.error:
                raise RuntimeError(f"Chunk {i}: {verdict.error.split(':')[0]}")
            row = dict(run=run.name, chunk=i, model=MODEL, cycle=a["cycle"], demo_try=a["demo_try"],
                       started_ns=a["started_ns"], goal=a["goal"], intent=intent,
                       before=before_files, after=after_files, original=a["verdict"]["sequence_success"],
                       original_subgoal=a["verdict"]["success"], verdict=verdict.to_dict())
            print(json.dumps(row), file=f, flush=True)
            print(f"{i:02}  {row['original']} -> {verdict.sequence_success}  {verdict.sequence_evidence}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.run.resolve(), args.output)
