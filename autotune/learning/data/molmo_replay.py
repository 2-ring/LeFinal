"""Replay Molmo windows with the logged prompt, policy proposals and actual stream goals.

    .venv/bin/python -m autotune.learning.data.molmo_replay RUN

Use the follower calibration from the run. Verify it against the recorded goal stream
before drawing any commands. For accepted chunks the policy log records the first
non-stale raw target. Targets in "played" already have the rate limits applied.
"""

import argparse
import bisect
import csv
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from autotune.learning.data.astra_replay import (
    CYAN, FPS, MUTED, NS, VERDICTS, WHITE, WIDTH, Camera, font, load_jsonl, paragraph,
)
from autotune.robot.units import JOINTS, Units

HOLD = 45  # 1.5 seconds to read the last decision
GREEN, RED, GOLD = "#65e6ac", "#ff9187", "#ffd18a"
COLS = (375, 505, 635, 770, 902, 1040)


def match_steps(window, proposals, goals, units):
    """Match the scheduled targets to successful sends, skipping keep-alive repeats.

    A window may expire partway through its last chunk. Don't display the unused tail.
    """
    steps = []
    cursor = 0
    for p in proposals:
        for number, target in enumerate(p.get("played") or [], 1):
            while cursor < len(goals):
                goal = goals[cursor]
                cursor += 1
                if goal["t_ns"] < p["t_ns"]:
                    continue
                joints = units.joints_to_degrees(np.asarray(goal["joints"]))[0]
                opening = float(units.percent_to_gripper(target[5]))
                # Policy targets are rounded to two decimals in vla.jsonl.
                if np.max(np.abs(joints - target[:5])) <= .006 and abs(opening - goal["gripper_opening"]) < .001:
                    steps.append((goal["t_ns"], p["chunk"], number, target, goal["gripper_opening"] * 100))
                    break
    if len(steps) != window["details"]["streamed_steps"]:
        raise ValueError(f"Cannot reconcile cycle {window['cycle']} check {window['check']} with stream_goals.jsonl. "
                         "Check the recording and follower calibration.")
    return steps


def windows(run, units):
    proposals = load_jsonl(run / "vla.jsonl")
    path = run / "stream_goals.jsonl"
    goals = load_jsonl(path) if path.exists() else []
    for r in load_jsonl(run / "attempts.jsonl"):
        if r.get("phase") != "vla_attempt":
            continue
        def inside(row):
            return r["started_ns"] <= row["t_ns"] <= r["finished_ns"]

        ps = list(filter(inside, proposals))
        if len(ps) != r["details"]["chunks"]:
            raise ValueError("Incomplete policy log")
        steps = match_steps(r, ps, list(filter(inside, goals)), units)
        yield r, ps, steps


def label(draw, x, y, text, color=WHITE, size=21, anchor="lt"):
    draw.text((x, y), text, color, font(size, True), anchor=anchor)


def values(draw, y, target, color):
    for x, value in zip(COLS, target):
        label(draw, x, y, f"{value:.2f}", color, 22, "mt")


def panel(r, ps, steps, height):
    im = Image.new("RGB", (WIDTH, height), "#101822")
    d = ImageDraw.Draw(im)
    label(d, 22, 18, f"MOLMO   /   CYCLE {r['cycle']:02}      WINDOW {r['check']:02}", CYAN, 23)
    label(d, 640, 20, "PROMPT FOR ALL CHUNKS IN THIS WINDOW", MUTED, 18)
    paragraph(d, 22, 55, 1396, 49, r["goal"], 34, True)
    label(d, 22, 585, "First usable target per chunk", WHITE, 23)
    label(d, 1416, 587, "Joints in degrees    /    Grip in policy %    /    Opening in robot %", MUTED, 19, "rt")
    for x, title in zip(COLS, ["Pan", "Lift", "Elbow", "Wrist flex", "Wrist roll", "Grip"]):
        label(d, x, 626, title, MUTED, 19, "mt")
    label(d, 22, 626, "Chunk", MUTED, 19)
    label(d, 128, 626, "Decision", MUTED, 19)
    label(d, 1176, 626, "Jump", MUTED, 19, "mt")
    label(d, 1350, 626, "Steps sent", MUTED, 19, "mt")
    for j, p in enumerate(ps):
        y = 655 + 36 * j
        count = sum(s[1] == p["chunk"] for s in steps)
        d.rectangle((16, y, 1423, y + 34), "#192635" if j % 2 == 0 else "#14202d")
        label(d, 45, y + 6, f"{p['chunk']:02}", WHITE)
        if p.get("first_action") is None or p.get("start_jump_deg") is None:
            stale = "first_action" not in p
            label(d, 128, y + 6, "Stale" if stale else "Rejected", GOLD if stale else RED)
            label(d, 330, y + 6, p.get("rejected") or "No usable target logged", MUTED, 19)
        else:
            label(d, 128, y + 6, "Rejected" if p["rejected"] else "Accepted", RED if p["rejected"] else GREEN)
            values(d, y + 6, p["first_action"], WHITE)
            label(d, 1176, y + 6, f"{p['start_jump_deg']:.1f}°", RED if p["rejected"] else MUTED, 21, "mt")
        label(d, 1350, y + 6, str(count), WHITE, 21, "mt")
    y = height - 202
    d.rectangle((16, y, 1423, y + 56), "#20394b")
    verdict = r["verdict"]
    status, color = VERDICTS[verdict.get("success")]
    label(d, 22, y + 83, "SUBGOAL", MUTED)
    label(d, 162, y + 81, status, color, 24)
    label(d, 1416, y + 83, "EARLY STOP" if r["stopped_by"] == "refused" else r["stopped_by"].replace("_", " ").upper(),
          MUTED, 19, "rt")
    paragraph(d, 22, y + 121, 1390, 74, verdict.get("evidence") or "No explanation recorded.", 23)
    return im


def render(run, output, units):
    clips = list(windows(run, units))
    if not clips:
        raise ValueError("No Molmo attempts recorded")
    height = 872 + max(len(ps) for _, ps, _ in clips) * 36
    rows = load_jsonl(run / "frames.jsonl")
    stand, wrist = Camera(run, rows, "stand", 800), Camera(run, rows, "wrist", 600)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        video, table, chapters = (Path(tmp) / name for name in ("video.mp4", "sent.csv", "chapters.txt"))
        with chapters.open("w") as meta, table.open("w", newline="") as f:
            print(";FFMETADATA1", file=meta)
            writer = csv.writer(f)
            writer.writerow(["video_s", "timestamp_ns", "cycle", "window", "prompt", "chunk", "step",
                             *(name + "_deg" for name in JOINTS), "grip_policy_pct", "opening_robot_pct"])
            offset = 0
            for r, ps, steps in clips:
                n = max(1, round((r["finished_ns"] - r["started_ns"]) * FPS / NS))
                title = f"Cycle {r['cycle']} - Window {r['check']}"
                print(f"{offset/FPS:6.2f}s  {title}  {len(ps)} chunks  {len(steps)} steps", flush=True)
                print("[CHAPTER]", f"TIMEBASE=1/{FPS}", f"START={offset}", f"END={offset+n+HOLD}",
                      f"title={title}", sep="\n", file=meta)
                for t, chunk, step, target, opening in steps:
                    writer.writerow([round(offset/FPS + (t-r["started_ns"])/NS, 5), t, r["cycle"], r["check"],
                                     r["goal"], chunk, step, *target, round(opening, 4)])
                offset += n + HOLD
        cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{height}",
               "-r", str(FPS), "-i", "pipe:0", "-f", "ffmetadata", "-i", str(chapters), "-map", "0:v",
               "-map_chapters", "1", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for r, ps, steps in clips:
                base = panel(r, ps, steps, height)
                n = max(1, round((r["finished_ns"] - r["started_ns"]) * FPS / NS))
                decisions = [p["t_ns"] for p in ps]
                sends = [s[0] for s in steps]
                for k in range(n + 1):
                    t = r["finished_ns"] if k == n else r["started_ns"] + k * NS // FPS
                    im = base.copy()
                    d = ImageDraw.Draw(im)
                    index = bisect.bisect_right(decisions, t) - 1
                    sent = bisect.bisect_right(sends, t) - 1
                    if index >= 0:
                        y = 655 + 36 * index
                        d.rectangle((16, y, 1423, y + 34), outline=CYAN, width=2)
                    label(d, 1416, 18, "END FRAME" if k == n else f"{(t-r['started_ns'])/NS:.2f} s", CYAN, 22, "rt")
                    y = height - 184
                    if sent < 0:
                        label(d, 28, y, "No command sent" if k == n else "No command sent yet", CYAN)
                    else:
                        _, chunk, step, target, opening = steps[sent]
                        label(d, 28, y, f"Sent   {chunk:02}  /  Step {step:02}", CYAN, 22)
                        values(d, y, target, CYAN)
                        label(d, 1408, y, f"Opening  {opening:.1f}%", GOLD, 22, "rt")
                    frame = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
                    frame[110:560, 16:816] = stand.at(t)
                    frame[110:560, 824:1424] = wrist.at(t)
                    frame[565:571, 16:1424] = (65, 51, 39)
                    frame[565:571, 16:16 + 1408 * k // n] = (255, 220, 104)
                    for _ in range(HOLD if k == n else 1):
                        encoder.stdin.write(memoryview(frame))
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, cmd)
        video.replace(output)
        table.replace(output.with_suffix(".csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = args.run.resolve()
    destination = args.output or folder.parent.parent / "previews" / folder.name / "molmo-commands.mp4"
    render(folder, destination, Units.load(run=folder))
    print(destination)
