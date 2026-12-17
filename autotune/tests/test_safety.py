import dataclasses

import numpy as np
import pytest

from autotune.policies.vla.controller import VLAConfig
from autotune.policies.vla.safety import BASE_ARTIFACT, BASE_CLOSE_PCT, decode_base_close, playable, safe_steps
from autotune.robot.units import LEROBOT_NAMES, Units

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
    target = CURRENT + [10, 0, 0, 0, 0, 15]
    steps, jump, reason = safe_steps(chunk(*[target] * 6), CURRENT, CFG)
    assert reason is None and jump == pytest.approx(10)
    assert np.allclose(np.diff(np.r_[[CURRENT], steps][:, 0]).max(), CFG.max_step_deg)
    assert np.abs(np.diff(np.r_[[CURRENT], steps][:, 5])).max() <= CFG.max_gripper_step_pct + 1e-9
    assert steps[-1][0] <= target[0]


@pytest.mark.parametrize("motor", range(6), ids=LEROBOT_NAMES)
@pytest.mark.parametrize("side", [0, 1])
def test_every_motor_accepts_the_limit_and_rejects_just_beyond(motor, side):
    units = Units.load()
    boundary = CURRENT.copy()
    boundary[motor] = units.action_limits()[side, motor]
    steps, _, problem = safe_steps(chunk(boundary), boundary, CFG, units=units)
    assert problem is None and np.array_equal(steps[0], boundary)
    outside = boundary.copy()
    outside[motor] = np.nextafter(boundary[motor], np.inf if side else -np.inf)
    steps, _, problem = safe_steps(chunk(CURRENT, outside), CURRENT, CFG, units=units)
    assert steps is None and f"step 2 {LEROBOT_NAMES[motor]}" in problem


@pytest.mark.parametrize("side", [0, 1])
def test_float32_endpoints_round_back_inside_limits_without_accepting_neighbors(side):
    units = Units.load()
    limits = units.action_limits()
    boundary = limits[side]
    wire = boundary.astype(np.float32)
    raw = wire.astype(float)[None, :]  # the controller widens predictions before validation
    steps, _, problem = safe_steps(raw, boundary, CFG, units=units)
    assert problem is None
    np.testing.assert_array_equal(steps[0], np.clip(raw[0], *limits))
    np.testing.assert_array_equal(raw[0], wire)
    for motor in range(6):
        outside = wire.copy()
        outside[motor] = np.nextafter(wire[motor], np.float32(np.inf if side else -np.inf))
        steps, _, problem = safe_steps(outside[None, :], boundary, CFG, units=units)
        assert steps is None and LEROBOT_NAMES[motor] in problem


@pytest.mark.parametrize("index", [0, 3, 29])
def test_invalid_gripper_rejects_even_skipped_or_future_steps(index):
    actions = np.tile(CURRENT, (30, 1))
    actions[index, 5] = -0.19
    steps, _, problem = safe_steps(actions, CURRENT, CFG, window=slice(2, 17))
    assert steps is None and "gripper.pos=-0.19" in problem


def test_base_close_decoding_preserves_raw_and_obeys_all_limits():
    units = Units.load()
    cfg = dataclasses.replace(CFG, deployment="lefinal-so101", decode_base_close=True)
    raw = np.tile(CURRENT, (30, 1))
    raw[:, 5] = [8.45, 4, 0.21, BASE_CLOSE_PCT] + [-0.19] * 26
    original = raw.copy()
    targets = decode_base_close(raw, cfg, units, BASE_ARTIFACT)
    assert np.array_equal(original, raw)
    assert np.array_equal(targets[:, :5], raw[:, :5])
    assert np.array_equal(targets[:3], raw[:3])
    floor = units.action_limits()[0, 5]
    assert np.all(targets[3:, 5] == floor)
    steps, _, problem = safe_steps(targets, CURRENT, cfg, units=units, window=slice(10, 25))
    assert problem is None and steps[-1, 5] == floor
    assert np.max(np.abs(np.diff(np.r_[CURRENT[5], steps[:, 5]]))) <= cfg.max_gripper_step_pct
    assert np.all(units.from_lerobot(steps)[1] >= 0)
    assert safe_steps(targets, CURRENT, cfg, units=units, window=None)[0] is None


@pytest.mark.parametrize("case", ["disabled", "tuned", "other_artifact", "too_low", "too_high", "joint", "isolated", "nan"])
def test_base_close_is_not_a_general_clip(case):
    units = Units.load()
    cfg = dataclasses.replace(CFG, deployment="lefinal-so101", decode_base_close=True)
    raw = np.tile(CURRENT, (30, 1))
    raw[3:, 5] = -0.2
    if case == "disabled":
        cfg = dataclasses.replace(cfg, decode_base_close=False)
    elif case == "tuned":
        cfg = dataclasses.replace(cfg, deployment="lefinal-so101-tuned")
    elif case == "too_low":
        raw[0, 5] = np.nextafter(BASE_CLOSE_PCT, -np.inf)
    elif case == "too_high":
        raw[-1, 5] = 80
    elif case == "joint":
        raw[-1, 1] = 200
    elif case == "isolated":
        raw[0, 5] = -0.19
    elif case == "nan":
        raw[0, 5] = np.nan
    targets = decode_base_close(raw, cfg, units, "different" if case == "other_artifact" else BASE_ARTIFACT)
    assert safe_steps(targets, CURRENT, cfg, units=units, window=slice(10, 25))[2]


def test_limits_use_the_active_calibration_and_available_jaw_travel():
    units = Units.load()
    narrow = dataclasses.replace(units, joint_ranges=((units.mids[0] - 10, units.mids[0] + 10),
                                                      *units.joint_ranges[1:]))
    assert safe_steps(chunk(CURRENT), CURRENT, CFG, units=units)[2] is None
    assert "shoulder_pan" in safe_steps(chunk(CURRENT), CURRENT, CFG, units=narrow)[2]
    assert units.action_limits()[0, 5] == pytest.approx(1 / (3051 - 1569) * 100)
    assert units.action_limits()[1, 5] == pytest.approx(65.91416804)
    assert "gripper" in safe_steps(chunk([*CURRENT[:5], 80]), CURRENT, CFG, units=units)[2]


def test_jump_is_checked_only_at_the_first_playable_step():
    far = CURRENT + [CFG.max_start_jump_deg + 5, 0, 0, 0, 0, 0]
    steps, jump, problem = safe_steps(chunk(far, CURRENT), CURRENT, CFG, window=slice(1, 2))
    assert problem is None and jump == 0 and np.array_equal(steps, chunk(CURRENT))
    steps, _, problem = safe_steps(chunk(far), CURRENT, CFG, window=None)
    assert steps is None and problem is None


def test_playable_keeps_the_non_stale_rest_of_a_chunk():
    assert playable(30, 0, 15, 6) == slice(0, 15)
    assert playable(30, 16, 15, 6) == slice(16, 30)   # 14 non-stale steps left: play them all
    assert playable(30, 24, 15, 6) == slice(24, 30)   # exactly the minimum
    assert playable(30, 25, 15, 6) is None            # 5 left: re-plan
    assert playable(30, -1, 15, 6) == slice(0, 15)    # clock skew never indexes backwards

def test_step_cap_must_bind_under_the_stream_speed_cap(tmp_path):
    raw = (VLAConfig.load.__defaults__[0]).read_text().replace("max_step_deg = 2.2", "max_step_deg = 3.0")
    path = tmp_path / "vla.toml"
    path.write_text(raw)
    with pytest.raises(ValueError):
        VLAConfig.load(path)
    assert dataclasses.is_dataclass(CFG)
