"""Safety limits applied to every run of VLA actions before it reaches the arm.

MolmoAct2 can propose a first step 30-70 deg away from the current pose when the arm is
somewhere unfamiliar, so a chunk is rejected if its first played step jumps too far, and
every step is clamped to a maximum change. RUA separately enforces joint limits, tracking
and the stream's joint-speed cap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from autotune.policies.vla.controller import VLAConfig


def safe_steps(actions: np.ndarray, current: np.ndarray, cfg: "VLAConfig",
               measured: np.ndarray | None = None) -> tuple[np.ndarray | None, float, str | None]:
    """Clamp a run of (N, 6) LeRobot actions so each step moves at most max_step from the last.

    Returns (steps, start_jump_deg, None), or (None, start_jump_deg, reason) when the run must not be
    played: wrong shape, non-finite values (NaN passes every comparison), or a first step further
    than max_start_jump_deg from `current` (the commanded target) or from `measured`."""
    actions = np.asarray(actions, dtype=float)
    current = np.asarray(current, dtype=float)
    measured = current if measured is None else np.asarray(measured, dtype=float)
    if actions.ndim != 2 or actions.shape[1] != 6 or len(actions) == 0 or current.shape != (6,) or measured.shape != (6,):
        return None, float("nan"), f"bad shape {actions.shape} / {current.shape}"
    if not (np.isfinite(actions).all() and np.isfinite(current).all() and np.isfinite(measured).all()):
        return None, float("nan"), "non-finite values"
    jump = float(max(np.abs(actions[0, :5] - current[:5]).max(), np.abs(actions[0, :5] - measured[:5]).max()))
    if jump > cfg.max_start_jump_deg:
        return None, jump, f"first step {jump:.0f} deg from the current pose (limit {cfg.max_start_jump_deg})"
    limit = np.array([cfg.max_step_deg] * 5 + [cfg.max_gripper_step_pct])
    out, previous = np.empty_like(actions), current.copy()
    for i, target in enumerate(actions):
        previous = previous + np.clip(target - previous, -limit, limit)
        out[i] = previous
    return out, jump, None


def playable(chunk_length: int, stale: int, steps_per_chunk: int, min_playable: int) -> slice | None:
    """The non-stale steps of a chunk to play (at most steps_per_chunk), or None when fewer than
    min_playable remain after dropping the `stale` steps that went by during the request."""
    stale = max(0, stale)
    if chunk_length - stale < min_playable:
        return None
    return slice(stale, min(chunk_length, stale + steps_per_chunk))
