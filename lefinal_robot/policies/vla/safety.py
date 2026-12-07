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
    from lefinal_robot.policies.vla.controller import VLAConfig


def safe_steps(actions: np.ndarray, current: np.ndarray, cfg: "VLAConfig") -> tuple[np.ndarray | None, float]:
    """Clamp a run of (N,6) LeRobot actions so each step moves at most max_step from the last.

    Returns (None, jump) if the first step is more than max_start_jump_deg from `current`."""
    jump = float(np.abs(actions[0, :5] - current[:5]).max())
    if jump > cfg.max_start_jump_deg:
        return None, jump
    limit = np.array([cfg.max_step_deg] * 5 + [cfg.max_gripper_step_pct])
    out, previous = np.empty_like(actions), current.astype(float)
    for i, target in enumerate(actions):
        previous = previous + np.clip(target - previous, -limit, limit)
        out[i] = previous
    return out, jump
