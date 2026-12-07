import numpy as np
import pytest

from autotune.robot.units import Units

U = Units.load()


def test_lerobot_round_trip_is_exact():
    x = np.array([[20, -55, 75, 30, -90, 60.0], [-40, 10, -30, 80, 45, 20.0]])
    joints, opening = U.from_lerobot(x)
    assert np.allclose(U.to_lerobot(joints, opening), x, atol=1e-9)


def test_rua_round_trip_is_exact():
    rad = np.array([[0.04, -1.66, 1.59, 0.21, 0.25]])
    assert np.allclose(U.degrees_to_joints(U.joints_to_degrees(rad)), rad, atol=1e-12)


def test_known_pose_matches_lerobot_reading():
    # the same resting pose read by RUA (rad) and LeRobot (deg) on 2026-12-07
    deg = U.joints_to_degrees(np.array([[0.04, -1.66, 1.59, 0.21, 0.25]]))[0]
    assert np.allclose(deg, [1.4, -85.6, 94.2, 21.3, 11.7], atol=1.5)


def test_gripper_opening_is_clipped_to_rua_range():
    assert U.percent_to_gripper(np.array([100.0]))[0] == 1.0
    assert U.gripper_to_percent(np.array([1.0]))[0] == pytest.approx(73.6, abs=0.1)


def test_negative_joint_signs_are_refused(tmp_path):
    from autotune.paths import FOLLOWER_CALIBRATION_DIR, PROFILE
    profile = tmp_path / "so101.toml"
    profile.write_text(PROFILE.read_text().replace("joint_signs = [1, 1, 1, 1, 1]", "joint_signs = [1, -1, 1, 1, 1]"))
    with pytest.raises(ValueError):
        Units.load(profile, FOLLOWER_CALIBRATION_DIR)
