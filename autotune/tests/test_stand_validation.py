import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import cv2
import numpy as np
import pytest

from autotune.tests.station_sdk import requires_station
from autotune.robot.sensing.camera_model import CameraModel
from autotune.robot.sensing.kinematics import fk
from autotune.robot.sensing.stand_fit import marker_xyz, roundtrip
from autotune.robot.sensing.stand_teleop import JOINTS, LeaderLag, following, next_goal
from autotune.robot.sensing.stand_validation import Validator, score
from autotune.robot.sensing.validate_stand import activate, digest


def test_marker_rotates_with_jaw():
    pose = np.eye(4)
    pose[:3, 3] = [1, 2, 3]
    pose[:2, :2] = [[0, -1], [1, 0]]
    np.testing.assert_allclose(marker_xyz(pose, np.array([.01, 0, 0])), [1, 2.01, 3])


def test_sampling_rejects_moving_ambiguous_duplicate_and_stale(tmp_path):
    q = np.zeros(5)
    model = CameraModel(np.array([[440., 0, 640], [0, 440., 360], [0, 0, 1.]]),
                        np.array([.39, 0, 0, 0, 0, .67, 0, 0]), np.zeros(3),
                        np.array([0, 0, 1.]) - fk(q)[:3, 3], 1280, 720)
    assert roundtrip(model) < 1.
    model.save(tmp_path / "candidate.json")
    (tmp_path / "report.json").write_text(json.dumps({"marker_offset_m": [0, 0, 0]}))
    val = Validator(tmp_path)
    frame = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(frame, (640, 360), 10, (0, 0, 255), -1)
    extra = frame.copy()
    cv2.circle(extra, (740, 360), 10, (0, 0, 255), -1)
    for i in range(1, 31):
        t = i * 100_000_000
        val.measure(extra.copy() if i <= 10 else frame.copy(), q+i*.02 if i > 20 else q,
                    t, t-200_000_000 if 10 < i <= 20 else t)
    assert not val.samples
    for i in range(31, 55):
        t = i * 100_000_000
        val.measure(frame.copy(), q, t, t)
    assert len(val.samples) == 1
    assert val.samples[0]["error_cm"] < 1e-6


def diverse():
    return [dict(tool_m=[x, y, z], tilt_deg=z*300, delta_cm=[.2, .1])
            for x in [.18, .33] for y in [-.15, 0, .15] for z in [.06, .13, .20]]


def test_all_thresholds_and_coverage_must_pass():
    samples = diverse()
    assert score(samples)["passed"]
    assert not score(samples[:1]*20)["passed"]
    assert not score(samples[:-1])["passed"]
    for v in samples:
        v["delta_cm"] = [.4, .4]
    assert score(samples)["failed"] == ["bias"]
    samples[0]["delta_cm"] = [3., 0.]
    assert "maximum" in score(samples)["failed"]


def test_activation_protects_active_and_checks_candidate(tmp_path):
    active = tmp_path / "active"
    active.write_text("old")
    samples = diverse()
    for name in ["candidate.json", "report.json"]:
        (tmp_path / name).write_text("staged")
    (tmp_path / "samples.jsonl").write_text("\n".join(map(json.dumps, samples)))
    manifest = {k: digest(tmp_path / k) for k in ("candidate.json", "report.json", "active")}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    report = dict(score(samples), source="replay", completed=True, invalid_projections=0)
    (tmp_path / "validation.json").write_text(json.dumps(report))
    with pytest.raises(ValueError):
        activate(tmp_path, active)
    report["source"] = "teleop"
    (tmp_path / "validation.json").write_text(json.dumps(report))
    (tmp_path / "candidate.json").write_text("changed")
    with pytest.raises(ValueError):
        activate(tmp_path, active)
    assert active.read_text() == "old"
    (tmp_path / "candidate.json").write_text("staged")
    activate(tmp_path, active)
    assert active.read_text() == "staged"
    assert (tmp_path / "before.json").read_text() == "old"


def test_speed_and_lag():
    np.testing.assert_allclose(next_goal(np.ones(5)*.2, np.zeros(5), .02, np.zeros(5)), .016)
    for target, dt in [(1., .02), (.1, .5), (np.nan, .01)]:
        with pytest.raises(LeaderLag):
            next_goal(np.full(5, target), np.zeros(5), dt, np.zeros(5))


@requires_station
def test_clutch_anchors_and_stops_on_error():
    async def run():
        bot = MagicMock()
        bot.check = AsyncMock(return_value=[])
        bot.enable = AsyncMock()
        bot.observe = AsyncMock(return_value=SimpleNamespace(joints=np.zeros(5), gripper=.44))
        leader = MagicMock()
        leader.get_action.return_value = {j+".pos": 44. for j in JOINTS}
        lease = bot.station.holding_lease.return_value.__aenter__.return_value
        with pytest.raises(ConnectionError):
            async with following(bot, leader) as step:
                await step(np.zeros(5))
                cmd = lease.send.call_args.args[1]
                assert cmd.joints == [0.]*5 and cmd.gripper_opening == .44
                leader.get_action.side_effect = ConnectionError()
                await step(np.zeros(5))
        lease.stop_arm.assert_awaited_once()
    asyncio.run(run())


def test_limit_pauses_before_out_of_range_goal():
    from autotune.robot.sensing.stand_teleop import bounds, check_goal, JointLimit
    limits = bounds()
    q = np.zeros(5)
    q[1] = limits[0, 1] + .02
    with pytest.raises(JointLimit, match="shoulder_lift"):
        check_goal(q - .02, q, limits)
    check_goal(q + .02, q, limits)

def test_repeated_feedback_slows_advance_but_allows_reversal():
    measured = np.zeros(5)
    goal = measured.copy()
    for _ in range(20):
        goal = next_goal(np.full(5, .3), goal, .03, measured)
    assert np.all(goal <= .16)
    assert np.all(next_goal(measured, goal, .03, measured) < goal)
