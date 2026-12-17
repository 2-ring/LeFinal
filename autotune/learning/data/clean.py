"""Layer 2: deterministic cleaning of a recorded session. No models, no judgement.

From a run folder written by the agent + SessionRecorder:
  controller-*.jsonl  50 Hz joints (measured `positions`, commanded `command`); time =
                      file's start ns (in its name) + `seconds`
  state.jsonl         10 Hz measured gripper opening, mode, active command
  commands.jsonl      RUA commands; `gripper` commands carry the commanded jaw angle
  stream_goals.jsonl  VLA stream goals (commanded joints and gripper opening), if any
  frames.jsonl        every camera frame with its capture time

Rules, in order:
  1. Motion mask: a sample is "moving" when the joint command is changing or the gripper
     opening is changing. Everything else is a hold (the arm and scene are still), and
     holds are dropped. A short margin is kept around each motion so settling is included.
  2. Resample each motion interval onto a fixed-rate timeline (default 30 Hz).
  3. At each tick: observation = latest frame per camera (at or before the tick) +
     measured joints and gripper (interpolated); action = commanded joints (controller
     trace) and commanded gripper (the latest gripper command or stream goal) one tick later.
Nothing is smoothed or time-warped: every observation is a real frame at its real time.

Output: <run>/clean/timeline.npz, feedback.npz (including holds) and report.json
Usage: .venv/bin/python -m autotune.learning.data.clean <run folder>
"""

from __future__ import annotations

import bisect
import json
import re
import sys
from pathlib import Path

import numpy as np

FPS = 30
COMMAND_EPS = 1e-4       # rad per 20 ms: below this the command is not changing
GRIPPER_EPS = 0.004      # opening units per 100 ms
MARGIN_S = 0.15          # kept before/after each motion interval
MIN_SEGMENT_S = 0.3      # drop motion blips shorter than this
MAX_FRAME_AGE_S = 0.2    # a tick with no frame this recent for some camera is dropped


def load_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # tolerate a partial final line
                pass
    return out


def load_trace(run: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times, measured, commanded = [], [], []
    for path in sorted(run.glob("controller-*.jsonl")):
        start_ns = int(re.search(r"controller-(\d+)-trace", path.name).group(1))
        for rec in load_jsonl(path):
            times.append(start_ns + int(rec["seconds"] * 1e9))
            measured.append(rec["positions"])
            commanded.append(rec["command"])
    order = np.argsort(times)
    return np.array(times)[order], np.array(measured)[order], np.array(commanded)[order]


def commanded_gripper(run: Path, t_measured: np.ndarray, g_measured: np.ndarray):
    """Step function of the commanded gripper opening: RUA gripper commands (profile angles)
    and VLA stream goals, each from its own time. Before the first command: the measured opening."""
    from autotune.robot.units import GripperTravel

    travel = GripperTravel.for_run(run)
    events = []
    for record in load_jsonl(run / "commands.jsonl") if (run / "commands.jsonl").exists() else []:
        command = record.get("command") or {}
        if command.get("kind") == "gripper" and command.get("target_angle_radians") is not None:
            events.append((int(record["accepted_unix_nano"]), travel.opening(command["target_angle_radians"])))
    for goal in load_jsonl(run / "stream_goals.jsonl") if (run / "stream_goals.jsonl").exists() else []:
        if goal.get("gripper_opening") is not None:
            events.append((int(goal["t_ns"]), float(goal["gripper_opening"])))
    events.sort()
    times = [t for t, _ in events]

    def at(t_ns: int) -> float:
        i = bisect.bisect_right(times, t_ns) - 1
        return events[i][1] if i >= 0 else float(np.interp(t_ns, t_measured, g_measured))
    return at, len(events)


def intervals(mask: np.ndarray, t: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [a, b] of consecutive True values."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1)); start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


class MissingRecording(FileNotFoundError):
    pass


def state_joints(state):
    """Offline recovery only. Preserve native timestamps, including for pause checks."""
    if (len(state) < 3 or not state[0].get("arm") or len({s.get("arm") for s in state}) != 1
            or any(s.get("fault") or s.get("trip") for s in state)):
        raise MissingRecording("Recovery needs one fault-free arm with recorded state")
    times = np.array([s["t_ns"] for s in state], dtype=np.int64)
    delta = np.diff(times)
    if delta.min() <= 0 or delta.max() > 200_000_000 or np.median(delta) > 110_000_000:
        raise MissingRecording("Recovery needs ordered ~10 Hz state with no gap over 200 ms")
    arrays = []
    for key in ("measured_joints", "commanded_joints"):
        try:
            values = np.asarray([s.get(key) for s in state], dtype=float)
        except (ValueError, TypeError) as exc:
            raise MissingRecording(f"Incomplete {key} in state log") from exc
        if values.shape != (len(state), 5) or not np.isfinite(values).all():
            raise MissingRecording(f"Recovery needs five finite values per sample for {key}")
        arrays.append(values)
    return times, *arrays


def clean(run: Path, fps: int = FPS, *, recover_state: bool = False) -> dict:
    run = Path(run)
    missing_trace = not any(run.glob("controller-*.jsonl"))
    if missing_trace and not recover_state:
        raise MissingRecording(f"{run}: no controller-*.jsonl (the controller trace slice); was the run recorded "
                               "with a station whose traces folder RunLog could see?")
    for needed in ("state.jsonl", "frames.jsonl"):
        if not (run / needed).exists():
            raise MissingRecording(f"{run}: no {needed}; the session recorder did not run")
    samples = load_jsonl(run / "state.jsonl")
    state = [s for s in samples if s.get("gripper_opening") is not None]
    if not state:
        raise MissingRecording(f"{run}: state.jsonl has no gripper readings")
    t_g = np.array([s["t_ns"] for s in state]); g = np.array([s["gripper_opening"] for s in state])
    gripper_command, n_gripper_commands = commanded_gripper(run, t_g, g)
    frames = load_jsonl(run / "frames.jsonl")
    cameras = sorted({f["camera"] for f in frames})
    frame_t = {c: [f["t_ns"] for f in frames if f["camera"] == c] for c in cameras}
    frame_file = {c: [f["file"] for f in frames if f["camera"] == c] for c in cameras}

    # Use the same 20 ms motion detector for both sources. Interpolate training
    # targets and check pauses directly against the original samples below.
    if missing_trace:
        if (len(state) != len(samples) or cameras != ["stand", "wrist"]
                or not np.isfinite(g).all() or not n_gripper_commands
                or not (run / "recording.json").exists()):
            raise MissingRecording("Recovery needs a finished recording, both views and gripper commands")
        t_j, q_meas, q_cmd = state_joints(state)
        clock = np.arange(t_j[0], t_j[-1], 20_000_000)
        commands = np.column_stack([np.interp(clock, t_j, joint) for joint in q_cmd.T])
    else:
        t_j, q_meas, q_cmd = load_trace(run)
        clock, commands = t_j, q_cmd
    if len(clock) < 2:
        raise MissingRecording(f"{run}: the controller trace slice is empty")
    cmd_moving = np.r_[False, np.abs(np.diff(commands, axis=0)).max(axis=1) > COMMAND_EPS]
    g_on_j = np.interp(clock, t_g, g)
    grip_moving = np.r_[False, np.abs(np.diff(g_on_j)) > GRIPPER_EPS * (20 / 100)]
    moving = cmd_moving | grip_moving
    margin = int(MARGIN_S * 50)
    widened = np.convolve(moving.astype(int), np.ones(2 * margin + 1, int), "full")[margin:margin+len(clock)] > 0
    segments = [(clock[a], clock[b]) for a, b in intervals(widened, clock) if (clock[b] - clock[a]) / 1e9 >= MIN_SEGMENT_S]

    # 2-3. resample each segment
    dt = int(1e9 / fps)
    rows = {"t_ns": [], "segment": [], "state_joints": [], "state_gripper": [], "action_joints": [], "action_gripper": []}
    rows |= {f"frame_{c}": [] for c in cameras}
    dropped_no_frame = 0
    for k, (a, b) in enumerate(segments):
        for tick in range(a, b - dt + 1, dt):
            files = {}
            for c in cameras:
                i = bisect.bisect_right(frame_t[c], tick) - 1
                if i < 0 or (tick - frame_t[c][i]) / 1e9 > MAX_FRAME_AGE_S:
                    break
                files[c] = frame_file[c][i]
            if len(files) < len(cameras):
                dropped_no_frame += 1
                continue
            nxt = tick + dt
            rows["t_ns"].append(tick); rows["segment"].append(k)
            rows["state_joints"].append([np.interp(tick, t_j, q_meas[:, j]) for j in range(q_meas.shape[1])])
            rows["state_gripper"].append(float(np.interp(tick, t_g, g)))
            rows["action_joints"].append([np.interp(nxt, t_j, q_cmd[:, j]) for j in range(q_cmd.shape[1])])
            rows["action_gripper"].append(gripper_command(nxt))
            for c in cameras:
                rows[f"frame_{c}"].append(files[c])

    out = run / "clean"; out.mkdir(exist_ok=True)
    # Keep native-rate feedback for checking pauses that the motion mask removed.
    np.savez(out / "feedback.npz", joint_ns=t_j, joints=q_meas, gripper_ns=t_g, gripper=g)
    np.savez(out / "timeline.npz", **{k: np.array(v) for k, v in rows.items()})
    total = (t_j[-1] - t_j[0]) / 1e9 if len(t_j) else 0
    kept = sum((b - a) / 1e9 for a, b in segments)
    report = {"fps": fps, "cameras": cameras, "recorded_s": round(total, 1), "kept_motion_s": round(kept, 1),
              "dropped_hold_s": round(total - kept, 1), "segments": len(segments), "ticks": len(rows["t_ns"]),
              "ticks_dropped_no_frame": dropped_no_frame, "gripper_commands": n_gripper_commands,
              "segment_spans_s": [[round((a - t_j[0]) / 1e9, 2), round((b - t_j[0]) / 1e9, 2)] for a, b in segments],
              "rules": {"command_eps_rad": COMMAND_EPS, "gripper_eps": GRIPPER_EPS, "margin_s": MARGIN_S,
                        "min_segment_s": MIN_SEGMENT_S, "max_frame_age_s": MAX_FRAME_AGE_S}}
    if missing_trace:
        report["joint_recovery"] = dict(source="state.jsonl", interpolation="linear",
                                        samples=len(t_j), rate_hz=round((len(t_j)-1) / total, 2),
                                        max_gap_ms=float(np.diff(t_j).max()) / 1e6)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(clean(Path(sys.argv[1])), indent=2))
