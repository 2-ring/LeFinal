"""Replay the Astra corrections from a hybrid run without rejudging or cleaning it.

    .venv/bin/python -m autotune.learning.data.astra_replay RUN [--full] [--verdicts OUTPUT.jsonl]

By default show every action with a short lead-in and time to inspect the result.
--full keeps the entire attempt, from handoff through the logged verdict.
"""

import argparse
import bisect
import json
import subprocess
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from autotune.judging.sequences import load_reviews, matching_review
from autotune.learning.data.clean import FPS, load_jsonl
from autotune.robot.recording.frames import read_bgr

NS = 1_000_000_000
WIDTH, HEIGHT = 1440, 908
WHITE, MUTED, CYAN = "#f4f7fc", "#b1bfd0", "#68dcff"
VERDICTS = {True: ("SUCCESS", "#65e6ac"), False: ("FAILURE", "#ff8d81"), None: ("UNRATED", MUTED)}


@dataclass
class Chunk:
    attempt: dict
    action: dict
    start: int
    end: int
    exported: str
    reevaluation: dict | None = None
    local_review: bool = False

    @property
    def frames(self):
        return max(1, round((self.end - self.start) * FPS / NS))

    @property
    def verdict(self):
        if self.reevaluation is not None:
            return self.reevaluation
        return self.attempt.get("verdict") or {}

    def phase(self, t):
        if t < self.action["started_ns"]:
            return "BEFORE"
        if t > self.action["finished_ns"]:
            return "AFTER"
        return "ACTION"


def chunks(run, full):
    attempts = [r for r in load_jsonl(run / "attempts.jsonl")
                if r.get("phase") == "demo" and r.get("controller") == "astra"]
    actions = [r for r in load_jsonl(run / "tools.jsonl")
               if r["name"] == "action_sequence" and r.get("controller") == "astra"]
    reviews = load_reviews(run)
    result = []
    actions.sort(key=lambda r: r["started_ns"])
    for index, action in enumerate(actions):
        begin, finish = action["started_ns"], action["finished_ns"]
        attempt = next((r for r in attempts if r["started_ns"] <= begin <= finish <= r["finished_ns"]), {})
        data = action.get("data") or {}
        if isinstance(data, dict) and data.get("demo_started_ns"):
            row = matching_review(action, reviews)
            # Split the full session between actions. Review completion can be several actions later.
            start = data["demo_started_ns"]
            if index:
                start = max(start, actions[index-1]["finished_ns"])
            end = attempt.get("t_ns", finish + NS // 2)
            if index + 1 < len(actions) and actions[index+1]["started_ns"] < end:
                end = finish + (actions[index+1]["started_ns"] - finish) // 2
            if index and actions[index-1]["finished_ns"] >= data["demo_started_ns"]:
                start += (begin - start) // 2
            attempt = dict(started_ns=begin, finished_ns=finish, cycle=attempt.get("cycle"),
                           demo_try=data["sequence"], goal=action["subgoal"], report=action["text"],
                           details={"intent": data["intent"]}, verdict=row["verdict"] if row else {})
        else:
            # Never infer individual verdicts from older multi-action runs.
            if attempt and sum(attempt["started_ns"] <= a["started_ns"] <= a["finished_ns"] <= attempt["finished_ns"]
                               for a in actions) > 1:
                attempt = {}
            start = attempt.get("started_ns", begin)
            end = max(finish, attempt.get("t_ns", finish))
        if not full:
            start = max(start, begin - NS // 2)
            end = min(end, finish + 2 * NS)
        exported = "UNKNOWN"
        if attempt.get("cycle") is not None and attempt.get("demo_try") is not None:
            manifest = run.parent.parent / "shards" / f"{run.name}-cycle{attempt['cycle']:03d}" / "manifest.json"
            if manifest.exists():
                segments = json.loads(manifest.read_text())["segments"]
                if all("demo_try" in s for s in segments):
                    exported = "YES" if any(s["run"] == run.name and s["demo_try"] == attempt["demo_try"]
                                            for s in segments) else "NO"
        result.append(Chunk(attempt, action, start, end, exported))
    if not result:
        raise ValueError(f"No recorded Astra action sequences in {run}")
    return result


@cache
def font(size, bold=False):
    name = "Arial Bold" if bold else "Arial"
    try:
        return ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{name}.ttf", size)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def paragraph(draw, x, y, width, height, text, size, bold=False):
    for pt in range(size, 13, -1):
        face = font(pt, bold)
        lines = [""]
        for word in text.split():
            line = (lines[-1] + " " + word).strip()
            if face.getlength(line) > width and lines[-1]:
                lines.append(word)
            else:
                lines[-1] = line
        if len(lines) * (pt + 5) <= height:
            break
    limit = height // (pt + 5)
    if len(lines) > limit:
        lines = lines[:limit]
        lines[-1] = lines[-1][:-4] + "..."
    for i, line in enumerate(lines):
        draw.text((x, y + i * (pt + 5)), line, WHITE, face, anchor="lt")


def overlay(chunk, number, total, phase):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#101822")
    draw = ImageDraw.Draw(image)
    a, v = chunk.attempt, chunk.verdict
    heading = "LOCAL REVIEW" if chunk.local_review else "ASTRA"
    draw.text((22, 18), f"{heading}   /   CHUNK {number:02} OF {total:02}", CYAN,
              font(20 if chunk.local_review else 24, True), anchor="lt")
    draw.text((372, 20), f"Cycle {a.get('cycle', '?')}    /    Sequence {a.get('demo_try', '?')}",
              MUTED, font(21, True), anchor="lt")
    if chunk.reevaluation is None:
        draw.text((1070, 20), "EXPORTED   " + chunk.exported, MUTED, font(20, True), anchor="rt")
    else:
        old, color = VERDICTS[(a.get("verdict") or {}).get("sequence_success")]
        draw.text((720, 20), "ORIGINAL INTENT", MUTED, font(20, True), anchor="lt")
        draw.text((915, 20), old, color, font(20, True), anchor="lt")
    draw.text((1416, 18), phase, CYAN if phase == "ACTION" else WHITE, font(24, True), anchor="rt")
    goal = a.get("goal") or chunk.action.get("subgoal") or "Unlabelled subgoal"
    paragraph(draw, 22, 57, 1396, 44, goal[0].upper() + goal[1:], 34, True)
    intent = (a.get("details") or {}).get("intent") or (chunk.action.get("data") or {}).get("intent")
    draw.text((22, 597), "INTENT", CYAN, font(20, True), anchor="lt")
    paragraph(draw, 132, 594, 1280, 84, intent or "No declared intent recorded.", 24)
    draw.rectangle((0, 683, WIDTH, HEIGHT), "#1c2837")
    draw.line((720, 704, 720, 886), "#445366", 2)
    chunk_label = "RECHECK" if chunk.reevaluation is not None else "CHUNK"
    for x, label, key, reason in [(22, chunk_label, "sequence_success", "sequence_evidence"),
                                  (746, "SUBGOAL", "success", "evidence")]:
        status, color = VERDICTS[v.get(key)]
        draw.text((x, 704), label, MUTED, font(22, True), anchor="lt")
        draw.text((x + 152, 700), status, color, font(28, True), anchor="lt")
        paragraph(draw, x, 747, 662, 150, v.get(reason) or "No verifier explanation recorded.", 23)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


class Camera:
    def __init__(self, run, rows, name, width):
        self.run, self.name, self.width = run, name, width
        self.times, self.files = zip(*sorted((r["t_ns"], r["file"]) for r in rows if r["camera"] == name))
        self.last = None

    def at(self, t):
        index = bisect.bisect_right(self.times, t) - 1
        if index < 0 or t - self.times[index] > NS // 2:
            raise ValueError(f"Missing {self.name} footage at {t} ns")
        if self.last != index:
            path = self.run / self.files[index]
            frame = read_bgr(path)
            if frame is None:
                raise ValueError(f"Cannot read {path}")
            self.view = cv2.resize(frame, (self.width, 450), interpolation=cv2.INTER_AREA)
            cv2.rectangle(self.view, (0, 0), (101, 32), (34, 24, 16), -1)
            cv2.putText(self.view, self.name.upper(), (12, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        .64, (250, 250, 250), 1, cv2.LINE_AA)
            self.last = index
        return self.view


def apply_reevaluation(run, clips, path):
    results = load_jsonl(path)
    if len(results) != len(clips):
        raise ValueError("Expected one new verdict for each action sequence")
    for i, (clip, row) in enumerate(zip(clips, results), 1):
        if (row["run"] != run.name or row["chunk"] != i or row["started_ns"] != clip.attempt["started_ns"]
                or row["intent"] != clip.attempt["details"]["intent"]):
            raise ValueError(f"Verdict does not match chunk {i}")
        clip.reevaluation = row["verdict"]
        clip.local_review = row.get("source") == "local_review"


def render(run, output, full=False, verdicts=None):
    clips = chunks(run, full)
    if verdicts is not None:
        apply_reevaluation(run, clips, verdicts)
    rows = load_jsonl(run / "frames.jsonl")
    stand, wrist = Camera(run, rows, "stand", 800), Camera(run, rows, "wrist", 600)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        metadata = Path(tmp) / "chapters.txt"
        with metadata.open("w") as f:
            print(";FFMETADATA1", file=f)
            offset = 0
            for i, clip in enumerate(clips, 1):
                status = VERDICTS[clip.verdict.get("sequence_success")][0]
                title = f"Chunk {i:02} - {status} - Cycle {clip.attempt.get('cycle', '?')}"
                print(f"{offset / FPS:6.2f}s  {title}  Exported {clip.exported}", flush=True)
                print("[CHAPTER]", f"TIMEBASE=1/{FPS}", f"START={offset}", f"END={offset + clip.frames}",
                      f"title={title}", sep="\n", file=f)
                offset += clip.frames
        video = Path(tmp) / "replay.mp4"
        cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0", "-f", "ffmetadata",
               "-i", str(metadata), "-map", "0:v", "-map_chapters", "1", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i, clip in enumerate(clips, 1):
                phase = None
                for n in range(clip.frames):
                    t = clip.start + n * NS // FPS
                    if phase != clip.phase(t):
                        phase = clip.phase(t)
                        frame = overlay(clip, i, len(clips), phase)
                    frame[110:560, 16:816] = stand.at(t)
                    frame[110:560, 824:1424] = wrist.at(t)
                    frame[565:571, 16:1424] = (65, 51, 39)
                    frame[565:571, 16:16 + 1408 * (n + 1) // clip.frames] = (255, 220, 104)
                    encoder.stdin.write(memoryview(frame))
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, cmd)
        video.replace(output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--full", action="store_true", help="Include planning and verification pauses")
    parser.add_argument("--output", type=Path, help="Destination MP4")
    parser.add_argument("--verdicts", type=Path, help="Overlay the results of autotune.judging.rejudge")
    args = parser.parse_args()
    folder = args.run.resolve()
    filename = "astra-full.mp4" if args.full else "astra-chunks.mp4"
    if args.verdicts:
        filename = "rechecked-" + filename
    render(folder, args.output or folder.parent.parent / "previews" / folder.name / filename,
           args.full, args.verdicts)
