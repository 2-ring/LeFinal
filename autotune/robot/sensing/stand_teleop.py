"""Relative leader control for calibration only. No follower serial access or gripper motion."""
from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
import json
from pathlib import Path
import time
import tomllib

import numpy as np

from autotune.paths import CONFIG_ENV, ROOT, FOLLOWER_CALIBRATION_DIR, PROFILE
from autotune.policies.vla.stream import JointStream
from autotune.robot.units import JOINTS, STEP

SPEED = .8


class LeaderLag(RuntimeError):
    """Stop the stream until the operator explicitly re-anchors the leader."""


@contextmanager
def leader_connection():
    from dotenv import dotenv_values
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    env = dotenv_values(CONFIG_ENV, interpolate=False)
    port = env["LEADER_PORT"].replace("/dev/tty.", "/dev/cu.")
    follower = env["FOLLOWER_PORT"].replace("/dev/tty.", "/dev/cu.")
    if port == follower or not Path(port).exists():
        raise ValueError(f"Check the leader USB connection and LEADER_PORT ({port})")
    config = SO101LeaderConfig(port=port, id=env["LEADER_ID"], calibration_dir=ROOT / "calibration/leader",
                               use_degrees=True)
    leader = SO101Leader(config)
    # Read only. Avoid LeRobot's automatic configuration and interactive recalibration.
    leader.bus.connect()
    try:
        if not leader.is_calibrated or any(leader.bus.sync_read("Torque_Enable", normalize=False).values()):
            raise RuntimeError("Check the leader calibration and ensure leader torque is off")
        yield leader
    finally:
        leader.bus.disconnect(disable_torque=False)


def angles(leader):
    action = leader.get_action()
    q = np.radians([action[name + ".pos"] for name in JOINTS])
    if not np.isfinite(q).all():
        raise ValueError("Invalid leader feedback")
    return q


class JointLimit(RuntimeError):
    """Recoverable pause before sending an out-of-range goal."""


def bounds():
    profile = tomllib.loads(PROFILE.read_text())["feetech"]
    name = profile["calibration_ids"]["arm"]
    cal = json.loads((FOLLOWER_CALIBRATION_DIR / f"{name}.json").read_text())
    raw = np.array([[cal[j]["range_min"], cal[j]["range_max"]] for j in JOINTS]).T
    return (raw - 2048)*STEP + np.array(profile["joint_offsets_radians"])


def check_goal(goal, measured, limits):
    if not np.isfinite(measured).all() or not np.isfinite(goal).all():
        raise RuntimeError("Invalid follower feedback or target")
    lo, hi = limits
    margin = .006
    outside = (goal < np.minimum(lo+margin, measured)) | (goal > np.maximum(hi-margin, measured))
    if outside.any():
        raise JointLimit(JOINTS[np.flatnonzero(outside)[0]])
    if np.max(np.abs(goal-measured)) > .23:
        raise LeaderLag("Follower is lagging. Stopping the stream.")


def next_goal(target, goal, dt, measured):
    if not 0 < dt <= .25 or not np.isfinite(target).all() or np.max(np.abs(target-goal)) > .35:
        raise LeaderLag("Leader moved too fast or update stalled. Stopping the stream.")
    # RUA publishes feedback more slowly than we send targets. Reduce the
    # step for joints already ahead of feedback, still allowing a reversal.
    gap = goal - measured
    advancing = (target-goal)*gap > 0
    scale = np.where(advancing, np.clip((.16-np.abs(gap))/.08, 0., 1.), 1.)
    step = SPEED * min(dt, 1/30) * scale
    return goal + np.clip(target-goal, -step, step)


@asynccontextmanager
async def following(bot, leader):
    """Each start anchors the leader at the current follower position, avoiding a jump."""
    bot.require_ready(await bot.check())
    limits = bounds()
    angles(leader)  # Check the input device before enabling torque.
    await bot.enable()
    async with bot.station.holding_lease("stand validation", required_cameras=["stand"]) as lease:
        obs = await bot.observe()
        if not 0 <= obs.gripper <= 1:
            raise RuntimeError("Jaw feedback outside the commandable range")
        origin = angles(leader)
        stream = JointStream(lease, bot.arm, 1., 1/30)
        goal = obs.joints.copy()
        last = time.monotonic()

        async def step(measured):
            nonlocal goal, last
            target = obs.joints + (angles(leader) - origin)
            now = time.monotonic()
            goal = next_goal(target, goal, now-last, measured)
            check_goal(goal, measured, limits)
            await stream.send(goal, obs.gripper)
            last = now
        try:
            yield step
        finally:
            problem = await stream.close()
            if problem:
                raise RuntimeError(problem)
