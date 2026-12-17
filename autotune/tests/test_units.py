import json

import numpy as np
import pytest

from autotune.paths import FOLLOWER_CALIBRATION_DIR, PROFILE
from autotune.robot.units import JOINTS, STEP, Units

U = Units.load()
CAL = json.loads((FOLLOWER_CALIBRATION_DIR / "hiwonder_follower_01.json").read_text())
LIMITS = np.array([[CAL[j]["range_min"], CAL[j]["range_max"]] for j in JOINTS])
# RUA opening 0..1 expressed as LeRobot percentages for the December 15 gripper.
CLOSED, OPEN = 1 / (3051 - 1569) * 100, 65.91416804


def test_lerobot_round_trip_is_exact():
    span = (LIMITS[:, 1] - LIMITS[:, 0]) * 180 / 4095
    x = np.linspace(np.r_[-span, CLOSED], np.r_[span, OPEN], 4096)
    joints, opening = U.from_lerobot(x)
    np.testing.assert_allclose(U.to_lerobot(joints, opening), x, rtol=0, atol=1e-8)


def test_rua_round_trip_is_exact():
    limits = (LIMITS.T - 2048) * (2 * np.pi / 4096) + U.offsets
    rad = np.linspace(*limits, 4096)
    opening = np.linspace(0, 1, len(rad))
    joints, grip = U.from_lerobot(U.to_lerobot(rad, opening))
    np.testing.assert_allclose(joints, rad, rtol=0, atol=1e-12)
    np.testing.assert_allclose(grip, opening, rtol=0, atol=1e-12)


def test_current_follower_pose_in_lerobot_units():
    # December 14 pose with the gripper 74 ticks above contact, now 1643 ticks.
    pose = np.array([[-0.0030679616, -1.5293788455, 1.4038060386, 0.0828349625, 0.0260776734]])
    expected = [7.164835, -84.13187, 96.26373, 4.087912, 1.5384616, 4.99325236]
    np.testing.assert_allclose(U.to_lerobot(pose, np.array([0.0748067345]))[0], expected, rtol=0, atol=1e-5)


def test_gripper_opening_is_clipped_to_rua_range():
    np.testing.assert_allclose(U.gripper_to_percent(np.array([0., 1.])), [CLOSED, OPEN], rtol=0, atol=1e-8)
    np.testing.assert_allclose(U.percent_to_gripper(np.array([-1., 0., (CLOSED + OPEN)/2, 83., 100.])),
                               [0, 0, .5, 1, 1], atol=1e-8)
    # These are continuous encoder coordinates, before RUA quantizes the serial command.
    np.testing.assert_allclose(U.gripper_steps([0., 1.]), [1570, 2545.84797036], atol=1e-6)
    assert U.gripper_range == (1569, 3051)
    assert U.travel.closed == 2 * STEP


def test_gripper_feedback_matches_rua_0_1_11_register_readback():
    opening = [0., .01024749787238449, .4139989140443321, .4888056485127386,
               .9806855463871924, 1.000155792344723]
    np.testing.assert_allclose(U.gripper_steps(opening), [1570, 1580, 1974, 2047, 2527, 2546], atol=1e-8)


@pytest.mark.parametrize("closed, ticks", [(0., 1569), (2 * STEP, 1570)])
def test_recorded_gripper_commands_use_the_run_profile(tmp_path, closed, ticks):
    from autotune.learning.data.clean import commanded_gripper
    from autotune.loop.cycle import last_commanded_gripper

    profile = "[gripper]\n" + (f"closed_position_radians = {closed}\n" if closed else "")
    meta = {"rua_profile": profile}
    if closed:
        meta["gripper_encoder_center"] = 2047
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    units = Units.load(run=tmp_path)
    assert units.gripper_steps(0) == pytest.approx(ticks)
    angles = [closed, (closed + 1.5) / 2]
    rows = [{"accepted_unix_nano": t, "command": {"kind": "gripper", "target_angle_radians": angle}}
            for t, angle in enumerate(angles, start=1)]
    (tmp_path / "commands.jsonl").write_text("\n".join(map(json.dumps, rows)))
    at, _ = commanded_gripper(tmp_path, np.array([0]), np.array([1.]))
    assert [at(1), at(2)] == pytest.approx([0., .5])
    assert last_commanded_gripper(tmp_path, 1) == pytest.approx(.5)


def test_negative_joint_signs_are_refused(tmp_path):
    profile = tmp_path / "so101.toml"
    profile.write_text(PROFILE.read_text().replace("joint_signs = [1, 1, 1, 1, 1]", "joint_signs = [1, -1, 1, 1, 1]"))
    with pytest.raises(ValueError):
        Units.load(profile, FOLLOWER_CALIBRATION_DIR)
