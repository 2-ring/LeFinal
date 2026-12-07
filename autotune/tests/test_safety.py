import dataclasses

import numpy as np
import pytest

from autotune.policies.vla.controller import VLAConfig
from autotune.policies.vla.safety import safe_steps, stale_limit

CFG = VLAConfig.load()
CURRENT = np.array([10, -60, 80, 30, -90, 50.0])


def chunk(*rows):
    return np.array(rows, dtype=float)


def test_nan_and_inf_are_rejected():
    for bad in (np.nan, np.inf, -np.inf):
        steps, _, reason = safe_steps(chunk([10, -60, 80, 30, -90, bad]), CURRENT, CFG)
        assert steps is None and reason == "non-finite values"
    steps, _, reason = safe_steps(chunk([10, -60, 80, 30, -90, 50]), np.array([np.nan] * 6), CFG)
    assert steps is None and reason == "non-finite values"


def test_bad_shapes_are_rejected():
    assert safe_steps(np.zeros((3, 5)), CURRENT, CFG)[0] is None
    assert safe_steps(np.zeros((0, 6)), CURRENT, CFG)[0] is None
    assert safe_steps(np.zeros(6), CURRENT, CFG)[0] is None


def test_far_first_step_is_rejected_against_target_and_measured():
    far = CURRENT + [CFG.max_start_jump_deg + 5, 0, 0, 0, 0, 0]
    assert safe_steps(chunk(far), CURRENT, CFG)[0] is None
    # close to the commanded target but far from where the arm actually is
    measured = CURRENT - [CFG.max_start_jump_deg + 5, 0, 0, 0, 0, 0]
    steps, jump, reason = safe_steps(chunk(CURRENT), CURRENT, CFG, measured=measured)
    assert steps is None and jump > CFG.max_start_jump_deg and "first step" in reason


def test_steps_are_clamped_from_the_current_pose():
    target = CURRENT + [10, 0, 0, 0, 0, 30]
    steps, jump, reason = safe_steps(chunk(*[target] * 6), CURRENT, CFG)
    assert reason is None and jump == pytest.approx(10)
    assert np.allclose(np.diff(np.r_[[CURRENT], steps][:, 0]).max(), CFG.max_step_deg)
    assert np.abs(np.diff(np.r_[[CURRENT], steps][:, 5])).max() <= CFG.max_gripper_step_pct + 1e-9
    assert steps[-1][0] <= target[0]


def test_stale_limit_is_half_the_horizon():
    assert stale_limit(30) == 15


def test_step_cap_must_bind_under_the_stream_speed_cap(tmp_path):
    raw = (VLAConfig.load.__defaults__[0]).read_text().replace("max_step_deg = 2.2", "max_step_deg = 3.0")
    path = tmp_path / "vla.toml"
    path.write_text(raw)
    with pytest.raises(ValueError):
        VLAConfig.load(path)
    assert dataclasses.is_dataclass(CFG)
