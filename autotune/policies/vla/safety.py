"""Safety limits applied to every run of VLA actions before it reaches the arm.

Check the entire decoded prediction before selecting steps or limiting rates. RUA separately
enforces joint limits, tracking and the stream's joint-speed cap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from autotune.robot.units import LEROBOT_NAMES, Units

if TYPE_CHECKING:
    from autotune.policies.vla.controller import VLAConfig


# action.q01[5] in the pinned LeRobot SO100_101 checkpoint (scripts/oscar/so101.yaml).
# Its normalized -1 means closed but decodes below zero in LeRobot percent.
BASE_ARTIFACT = "sha256:b6f756bcd8fd6be8791c27f730df0820c7aceefed34facf97ffcbd594ced8add"
BASE_CLOSE_PCT = float(np.float32(-0.30165568))
MAX_CLOSE_CORRECTION_PCT = 0.37  # current jaw floor minus checkpoint floor is 0.36913 pp


def decode_base_close(raw: np.ndarray, cfg: "VLAConfig", units: Units, artifact: str | None) -> np.ndarray:
    """Map a sustained base-model close to the calibrated stop. Leave anomalies for rejection."""
    if (not cfg.decode_base_close or artifact != BASE_ARTIFACT or cfg.deployment != "lefinal-so101"
            or cfg.semantics != "so101-degrees-gripper-percent-v1"
            or raw.ndim != 2 or raw.shape[1] != 6 or len(raw) < 2 or not np.isfinite(raw).all()):
        return raw
    floor = units.action_limits()[0, 5]
    grip = raw[:, 5]
    below = grip < floor
    if not below.any() or grip.min() < BASE_CLOSE_PCT or floor - grip.min() > MAX_CLOSE_CORRECTION_PCT:
        return raw
    # Do not turn a single bad sample in an otherwise open trajectory into a close.
    near = grip <= floor + MAX_CLOSE_CORRECTION_PCT
    supported = np.r_[False, near[:-1]] | np.r_[near[1:], False]
    if not supported[below].all():
        return raw
    decoded = raw.astype(float, copy=True)
    decoded[below, 5] = floor
    return decoded


def limit_problem(actions: np.ndarray, limits: np.ndarray) -> str | None:
    """Report the first offending raw step (one-based) without modifying any targets."""
    if actions.ndim != 2 or actions.shape[1] != 6 or len(actions) == 0:
        return f"bad shape {actions.shape}"
    if not np.isfinite(actions).all():
        return "non-finite values"
    lo, hi = limits
    invalid = (actions < lo) | (actions > hi)
    if invalid.any():
        i, j = np.argwhere(invalid)[0]
        unit = "percent" if j == 5 else "deg"
        return (f"step {i+1} {LEROBOT_NAMES[j]}={float(actions[i, j])} {unit} "
                f"outside [{lo[j]:.9g}, {hi[j]:.9g}]")
    return None


def safe_steps(actions: np.ndarray, current: np.ndarray, cfg: "VLAConfig",
               measured: np.ndarray | None = None, *, units: Units | None = None,
               window: slice | None = slice(None)) -> tuple[np.ndarray | None, float, str | None]:
    """Check all targets, then rate-limit the playback window. None means it's too stale to play."""
    actions = np.asarray(actions, dtype=float)
    current = np.asarray(current, dtype=float)
    measured = current if measured is None else np.asarray(measured, dtype=float)
    limits = (units or Units.load()).action_limits()
    if actions.ndim == 2 and actions.shape[1] == 6:
        # LeRobot exports float32. Only the exact wire encoding of an endpoint
        # can round back to that endpoint. Keep the actual command limits strict.
        lo, hi = limits
        low32, high32 = limits.astype(np.float32).astype(float)
        actions = np.where((actions < lo) & (actions == low32), lo, actions)
        actions = np.where((actions > hi) & (actions == high32), hi, actions)
    problem = limit_problem(actions, limits)
    if problem or window is None:
        return None, float("nan"), problem
    actions = actions[window]
    if len(actions) == 0 or current.shape != (6,) or measured.shape != (6,):
        return None, float("nan"), f"bad shape {actions.shape} / {current.shape} / {measured.shape}"
    if not (np.isfinite(current).all() and np.isfinite(measured).all()):
        return None, float("nan"), "non-finite values"
    jump = float(max(np.abs(actions[0, :5] - current[:5]).max(), np.abs(actions[0, :5] - measured[:5]).max()))
    if jump > cfg.max_start_jump_deg:
        return None, jump, f"first step {jump:.0f} deg from the current pose (limit {cfg.max_start_jump_deg})"
    limit = np.array([cfg.max_step_deg] * 5 + [cfg.max_gripper_step_pct])
    out, previous = np.empty_like(actions), current.copy()
    for i, target in enumerate(actions):
        previous = np.clip(target, previous - limit, previous + limit)
        out[i] = previous
    # Feedback can start outside the commandable range. A rate-limited intermediate
    # target must also be valid before any part of this window reaches the stream.
    problem = limit_problem(out, limits)
    if problem:
        return None, jump, f"rate-limited {problem}"
    return out, jump, None


def playable(chunk_length: int, stale: int, steps_per_chunk: int, min_playable: int) -> slice | None:
    """The non-stale steps of a chunk to play (at most steps_per_chunk), or None when fewer than
    min_playable remain after dropping the `stale` steps that went by during the request."""
    stale = max(0, stale)
    if chunk_length - stale < min_playable:
        return None
    return slice(stale, min(chunk_length, stale + steps_per_chunk))
