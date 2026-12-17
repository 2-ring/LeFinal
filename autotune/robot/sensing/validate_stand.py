"""Stage a fit, validate it live or replay a recording, and explicitly promote a passing fit."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import AsyncExitStack, nullcontext
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
import time

import cv2
import numpy as np

from autotune.paths import CALIBRATION_RUNS, STAND_CALIBRATION
from autotune.robot.recording.frames import frame_paths, read_bgr
from autotune.robot.sensing import stand_fit
from autotune.robot.sensing.stand_teleop import JointLimit, LeaderLag, following, leader_connection
from autotune.policies.vla.stream import StreamRefused
from autotune.robot.sensing.stand_validation import Validator, score

WINDOW = "Stand camera validation"
ROOT = CALIBRATION_RUNS / "validation"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def start(candidate, source):
    folder = ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + source)
    folder.mkdir(parents=True)
    for name in ("candidate.json", "report.json"):
        shutil.copyfile(candidate / name, folder / name)
    (folder / "manifest.json").write_text(json.dumps({name: digest(folder / name)
                                         for name in ("candidate.json", "report.json")} |
                                         {"active": digest(STAND_CALIBRATION)}, indent=2))
    print("Recording to", folder, flush=True)
    return folder, Validator(folder)


def save_sample(folder, validator, frame):
    s = validator.samples[-1]
    with (folder / "samples.jsonl").open("a") as f:
        f.write(json.dumps(s, allow_nan=False) + "\n")
    if not cv2.imwrite(str(folder / f"pose-{len(validator.samples):03d}.jpg"), frame):
        raise OSError("Cannot save overlay")
    print(f"Pose {len(validator.samples)}   {s['error_cm']:.2f} cm", flush=True)


def replay(candidate, run):
    """Evaluate a recorded session with fresh timestamps, using the same stationary filter."""
    from bisect import bisect_left
    states = {}
    with (run / "state.jsonl").open() as f:
        for line in f:
            s = json.loads(line)
            if s.get("measured_joints") and not (s.get("fault") or s.get("trip")):
                states[s["t_ns"]] = s["measured_joints"]
    times = sorted(states)
    frames = frame_paths(run, "stand")
    if not times or not frames:
        raise ValueError("Replay needs stand frames and measured joint states")
    folder, validator = start(candidate, "replay")
    last = 0
    for path in frames:
        t = int(path.stem)
        if t-last < 65_000_000:
            continue
        last = t
        i = bisect_left(times, t)
        nearest = min(times[max(0, i-1):i+1], key=lambda v: abs(v-t))
        frame = read_bgr(path)
        if validator.measure(frame, np.array(states[nearest]), t, nearest):
            save_sample(folder, validator, validator.overlay(frame, "Replay", "Recorded observations only"))
    return validator.finish(folder, "replay", True)


async def live(candidate, teleop=False, seconds=0):
    from autotune.robot.robot import Robot, mode
    from autotune.robot.recording.recorder import SessionRecorder
    source = "teleop" if teleop else "observe"
    tracking = False
    pause_message = "Preview   /   SPACE to start"
    last_space = 0.
    controls = "Q   Finish"
    if teleop:
        controls = "SPACE   Start / pause relative following     Q   Finish and hold     P   Finish and park"
    async with Robot.connect(cameras=["stand"]) as bot:
        bot.require_ready(await bot.check())
        with leader_connection() if teleop else nullcontext() as leader:
            folder, validator = start(candidate, source)
            recorder = SessionRecorder(bot.station, folder, ["stand"], camera_poll_hz=30)
            done, park = False, False
            deadline = time.monotonic() + seconds if seconds else None
            await recorder.start()
            try:
                async with AsyncExitStack() as control:
                    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(WINDOW, 1088, 612)
                    last = 0
                    while not deadline or time.monotonic() < deadline:
                        now = time.monotonic()
                        obs = await asyncio.wait_for(bot.observe(), timeout=.5)
                        t = obs.image_t_ns["stand"]
                        if max(abs(time.time_ns()-t), abs(time.time_ns()-obs.t_ns)) > 350_000_000:
                            raise RuntimeError("Stale camera or arm feedback")
                        if t != last:
                            last = t
                            frame = obs.images["stand"]
                            sample = validator.measure(frame, obs.joints, t, obs.t_ns)
                            label = "Following leader" if tracking else pause_message if teleop else "Observe only"
                            validator.overlay(frame, label, controls)
                            cv2.imshow(WINDOW, frame)
                            if sample:
                                save_sample(folder, validator, frame)
                        key = cv2.waitKey(1) & 255
                        if key in (ord("P"), ord("Q")):
                            key += 32
                        if (key in (27, ord("q")) or (teleop and key == ord("p"))
                                or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                            park = teleop and key == ord("p")
                            break
                        if teleop and key == 32 and (tracking or now-last_space > .6):
                            last_space = now
                            if tracking:
                                await control.aclose()
                                pause_message = "Paused   /   SPACE to resume"
                            else:
                                step = await control.enter_async_context(following(bot, leader))
                            tracking = not tracking
                            print("Following" if tracking else "Holding", flush=True)
                            validator.history.clear()
                        elif tracking:
                            try:
                                await step(obs.joints)
                            except (JointLimit, LeaderLag, StreamRefused) as error:
                                await control.aclose()
                                tracking = False
                                if isinstance(error, JointLimit):
                                    pause_message = f"Paused   /   {error} limit"
                                elif isinstance(error, LeaderLag):
                                    pause_message = "Too fast   /   paused"
                                else:
                                    pause_message = "Paused   /   RUA refusal"
                                    bot.require_ready(await bot.check())
                                print(error, flush=True)
                        await asyncio.sleep(max(.001, 1/30 - (time.monotonic()-now)))
                done = True
            finally:
                cv2.destroyAllWindows()
                counts = await recorder.stop()
                validator.finish(folder, source, done and counts["camera_errors"] == 0)
                print("Follower mode", mode(await bot._arm_state()), flush=True)
            if park:
                bot.require_ready(await bot.check())
                print("Parked and disabled" if await bot.park() else "Arm still holding", flush=True)


def activate(folder, active=STAND_CALIBRATION):
    report = json.loads((folder / "validation.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    if report["source"] not in ("teleop", "observe") or not report["passed"] or not report["completed"]:
        raise ValueError("A completed passing live validation is required")
    if any(digest(folder/name) != manifest[name] for name in ("candidate.json", "report.json")):
        raise ValueError("Candidate changed after validation")
    samples = [json.loads(line) for line in (folder / "samples.jsonl").read_text().splitlines()]
    if not score(samples)["passed"] or report["invalid_projections"] or digest(active) != manifest["active"]:
        raise ValueError("Checks failed or active calibration changed since recording")
    with (folder / "before.json").open("xb") as backup:
        backup.write(active.read_bytes())
    with NamedTemporaryFile(dir=active.parent, delete=False) as tmp:
        tmp.write((folder / "candidate.json").read_bytes())
    Path(tmp.name).replace(active)
    print("Installed", active, "backup", folder / "before.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    fit = sub.add_parser("fit")
    for name in ("current", "reference", "out"):
        fit.add_argument(name, type=Path)
    for name in ("live", "replay"):
        cmd = sub.add_parser(name)
        cmd.add_argument("candidate", type=Path)
        if name == "live":
            cmd.add_argument("--teleop", action="store_true", help="SPACE engages the leader. P parks, Q holds.")
            cmd.add_argument("--seconds", type=float, default=0, help="Stop and hold after N seconds")
        else:
            cmd.add_argument("run", type=Path)
    sub.add_parser("activate").add_argument("validation", type=Path)
    args = p.parse_args()
    if args.cmd == "fit":
        stand_fit.fit(args.current, args.reference, args.out)
    elif args.cmd == "live":
        asyncio.run(live(args.candidate, args.teleop, seconds=args.seconds))
    elif args.cmd == "replay":
        replay(args.candidate, args.run)
    else:
        activate(args.validation)


if __name__ == "__main__":
    main()
