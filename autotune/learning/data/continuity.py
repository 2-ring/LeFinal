"""Check a proposed cut in a demonstration against the original robot feedback."""

from __future__ import annotations

import numpy as np

MAX_JOINT_DEG = 2.0       # largest allowed excursion of any one joint
MAX_GRIPPER = 0.05        # fraction of full RUA gripper opening
MAX_SAMPLE_NS = 250_000_000  # state is normally sampled every 100 ms, joints every 20 ms
MAX_HOLD_GRIPPER_NS = 350_000_000  # two missed 10 Hz samples plus timing jitter


def _excursion(times, values, start, end, *, allow_hold_gap=False):
    """Return peak-to-peak over the cut and the longest sampling interval, or None."""
    lo = np.searchsorted(times, start, side="right") - 1
    hi = np.searchsorted(times, end, side="left")
    if lo < 0 or hi >= len(times) or hi <= lo:
        return None
    t = times[lo:hi + 1]
    dt = np.diff(t)
    x = values[lo:hi + 1]
    if (dt <= 0).any() or not np.isfinite(x).all():
        return None
    longest = int(dt.max())
    if longest > MAX_SAMPLE_NS:
        # Only bridge one dropout wholly inside a hold, with identical measured
        # openings on both sides. Never interpolate a cut endpoint across it.
        if not allow_hold_gap or longest > MAX_HOLD_GRIPPER_NS:
            return None
        gaps = np.flatnonzero(dt > MAX_SAMPLE_NS)
        if len(gaps) != 1:
            return None
        i = gaps[0]
        if t[i] < start or t[i + 1] > end or x[i] != x[i + 1]:
            return None
    # Only the part of the first and last sample intervals inside the pause counts.
    first = x[0] + (x[1] - x[0]) * ((start - t[0]) / dt[0])
    last = x[-1] - (x[-1] - x[-2]) * ((t[-1] - end) / dt[-1])
    return float(np.ptp(np.concatenate(([first], x[1:-1], [last])), axis=0).max()), longest


def stable_grip(feedback: dict, start: int, end: int) -> bool:
    """Check grip throughout a moving approach, including any removed holds."""
    if not {"gripper_ns", "gripper"} <= feedback.keys() or end <= start:
        return False
    grip = _excursion(feedback["gripper_ns"], feedback["gripper"], start, end)
    return grip is not None and grip[0] <= MAX_GRIPPER


def check_pause(feedback: dict, start: int, end: int) -> dict:
    """Fail closed on missing telemetry. A move away and back also breaks continuity."""
    check = {"joined": False, "gap_s": round((int(end) - int(start)) / 1e9, 4)}
    if not {"joint_ns", "joints", "gripper_ns", "gripper"} <= feedback.keys() or end <= start:
        return {**check, "reason": "missing feedback or invalid timestamps"}
    joints = _excursion(feedback["joint_ns"], feedback["joints"], start, end)
    gripper = _excursion(feedback["gripper_ns"], feedback["gripper"], start, end, allow_hold_gap=True)
    if joints is None or gripper is None:
        return {**check, "reason": "incomplete or invalid feedback"}
    joint_range, _ = joints
    grip, grip_gap = gripper
    if grip_gap > MAX_SAMPLE_NS:
        check["gripper_gap_s"] = grip_gap / 1e9
    degrees = float(np.degrees(joint_range))
    check.update(joint_range_deg=round(degrees, 4), gripper_range=round(grip, 5))
    if degrees > MAX_JOINT_DEG:
        return {**check, "reason": "joint movement"}
    if grip > MAX_GRIPPER:
        return {**check, "reason": "gripper movement"}
    return {**check, "joined": True}
