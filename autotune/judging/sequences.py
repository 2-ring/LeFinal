"""Training-only reviews. Flushed tools.jsonl actions are the durable work list.

A review only reads recorded files. Even a backlogged worker sees the same frames
as an offline retry, never a live view of the robot's later pose.
"""

import asyncio
import json
import time
from pathlib import Path

from autotune.judging.verifier import MODEL, Verdict, verify
from autotune.learning.data.clean import MAX_FRAME_AGE_S, load_jsonl
from autotune.loop.attempt import SETTLE_S
from autotune.robot.recording.frames import frame_bytes

REVIEWS = "sequence_verdicts.jsonl"
NS = 1_000_000_000


def load_reviews(run: Path) -> dict:
    path = run / REVIEWS
    return {row["call_id"]: row for row in load_jsonl(path)} if path.exists() else {}


def matching_review(action, reviews):
    data = action.get("data") or {}
    row = reviews.get(data.get("call_id"))
    if (row and row["started_ns"] == action["started_ns"] and row["finished_ns"] == action["finished_ns"]
            and row["goal"] == action["subgoal"] and row["intent"] == data["intent"]):
        return row
    return None


def sequence_views(run, action):
    """Use the last pre-motion and first settled frames, bounded by the next motion."""
    data = action["data"]
    frames = load_jsonl(run / "frames.jsonl")
    declarations = load_jsonl(run / "intents.jsonl")
    declared = [r for r in declarations if r["call_id"] == data["call_id"]]
    if (len(declared) != 1 or declared[0]["t_ns"] > action["started_ns"]
            or declared[0]["intent"] != data["intent"] or declared[0]["subgoal"] != action["subgoal"]):
        raise ValueError("Missing or mismatched pre-motion intent")
    next_motion = min((r["t_ns"] for r in declarations if r["t_ns"] > action["finished_ns"]), default=float("inf"))
    start = action["started_ns"]
    settled = action["finished_ns"] + round(SETTLE_S * NS)
    tolerance = round(MAX_FRAME_AGE_S * NS)
    before, after = {}, {}
    for camera in ("stand", "wrist"):
        rows = [r for r in frames if r["camera"] == camera]
        pre = max((r for r in rows if start - tolerance <= r["t_ns"] <= start),
                  key=lambda r: r["t_ns"], default=None)
        post = min((r for r in rows if settled <= r["t_ns"] <= settled + tolerance and r["t_ns"] < next_motion),
                   key=lambda r: r["t_ns"], default=None)
        if not pre or not post:
            raise ValueError(f"No uncontaminated {camera} frame pair for {data['call_id']}")
        before[camera], after[camera] = pre["file"], post["file"]
    return before, after


def review(run, task, action):
    data = action["data"]
    row = dict(call_id=data["call_id"], started_ns=action["started_ns"], finished_ns=action["finished_ns"],
               goal=action["subgoal"], intent=data["intent"], model=MODEL)
    try:
        before, after = sequence_views(run, action)
        row.update(before=before, after=after)
        images = [{c: frame_bytes(run / path) for c, path in files.items()} for files in (before, after)]
        verdict = verify(row["goal"], *images, task=task, robot_result=action["text"], intent=data["intent"])
    except Exception as error:
        verdict = Verdict(None, error=f"{type(error).__name__}: {error}")
    if verdict.error:
        print(f"[training] {data['call_id']} unrated: {verdict.error}", flush=True)
    row.update(t_ns=time.time_ns(), verdict=verdict.to_dict())
    with (run / REVIEWS).open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


class SequenceReviews:
    """Bound concurrent API calls and retain tasks until their verdicts are on disk."""

    def __init__(self, log, task):
        self.log, self.task = log, task
        self.limit = asyncio.Semaphore(2)
        self.pending = []

    def submit(self, action):
        self.pending.append(asyncio.create_task(self._run(action)))

    async def _run(self, action):
        try:
            # Give the recorder time to write both settled views while Astra continues.
            await asyncio.sleep(SETTLE_S + MAX_FRAME_AGE_S + 0.05)
            if self.log.recorder:
                self.log.recorder.flush()
            async with self.limit:
                await asyncio.to_thread(review, self.log.dir, self.task, action)
        except Exception as error:
            print(f"[training] review deferred: {error}", flush=True)

    def take_pending(self):
        jobs, self.pending = self.pending, []
        return jobs
