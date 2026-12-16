import asyncio
import tomllib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import cv2
import numpy as np
import pytest

from autotune.paths import PROFILE
from autotune.robot.robot import Robot, RobotNotReady, startup_hint
from autotune.robot.station.check_gripper import check_gripper
from autotune.robot.station.macos import prepare
from autotune.robot.units import Units


def station(opening, fault=None, stand_size=(1280, 720), wrist_size=(640, 480)):
    state = SimpleNamespace(mode="disabled", active_trip=None, interlocks=[], fault=fault, gripper_opening=opening)
    arm = SimpleNamespace(state=AsyncMock(return_value=state), enable=AsyncMock())
    frames = {name: cv2.imencode(".jpg", np.zeros(size[::-1], dtype=np.uint8))[1].tobytes()
              for name, size in (("stand", stand_size), ("wrist", wrist_size))}
    client = SimpleNamespace(arm=lambda name: arm, camera_jpeg=AsyncMock(side_effect=frames.__getitem__))
    robot = Robot(client, "arm")
    robot.camera_model = SimpleNamespace(width=1280, height=720)
    robot.units = Units((0.,) * 5, .74, (2048.,) * 5, (156, 3044))
    return robot, arm


def test_gripper_wrap_and_camera_mismatch_are_reported_before_enabling():
    robot, arm = station(4.271016686966372, "6: load 40C", (640, 480))
    problems = asyncio.run(robot.check())
    assert any("6: load" in p for p in problems)
    assert any("gripper" in p and "5741" in p for p in problems)
    assert any("one-turn" in p for p in problems)
    assert any("640x480" in p and "1280x720" in p for p in problems)
    with pytest.raises(RobotNotReady, match="gripper"):
        asyncio.run(robot.enable())
    arm.enable.assert_not_awaited()


@pytest.mark.parametrize("ticks,wrapped", [(6011, True), (1645 - 4096, True), (3045, False)])
def test_offset_hint_never_corrects_feedback_or_enables(ticks, wrapped):
    robot, arm = station(((ticks - 2047) * 2 * np.pi / 4096 + .74) / 1.5)
    with pytest.raises(RobotNotReady) as exc:
        asyncio.run(robot.enable())
    assert str(ticks) in str(exc.value)
    assert ("one-turn" in str(exc.value)) == wrapped
    arm.enable.assert_not_awaited()


@pytest.mark.parametrize("opening,fault", [(None, None), (float("nan"), None), (.5, "6: load 40C")])
def test_bad_feedback_blocks_enable(opening, fault):
    robot, arm = station(opening, fault)
    with pytest.raises(RobotNotReady):
        asyncio.run(robot.enable())
    arm.enable.assert_not_awaited()


def test_normal_feedback_passes_without_motion():
    robot, arm = station(.07)
    assert asyncio.run(robot.check()) == []
    arm.enable.assert_not_awaited()


@pytest.mark.parametrize("failure, expected", [(None, [.4, 0., .4]), ("old profile", [.4]), ("trip", [.4, 0.])])
def test_empty_gripper_check_stops_and_disables(failure, expected):
    robot, arm = station(.4)
    robot.units = Units.load()
    robot.station.state = AsyncMock(return_value=SimpleNamespace(lease=None))
    arm.enable.return_value = SimpleNamespace(completed=True)
    arm.disable = AsyncMock(return_value=SimpleNamespace(completed=True))

    async def move(opening):
        if failure == "trip" and opening == 0:
            return SimpleNamespace(completed=False, detail="motor 6 trip")
        angle = 1.5 * opening if failure == "old profile" else robot.units.travel.angle(opening)
        completion = SimpleNamespace(gripper=SimpleNamespace(kind="reached"))
        record = SimpleNamespace(command=SimpleNamespace(target_angle_radians=angle),
                                 phase=SimpleNamespace(completion=completion))
        return SimpleNamespace(completed=True, record=record)

    gripper = SimpleNamespace(set_gripper=AsyncMock(side_effect=move))

    @asynccontextmanager
    async def lease(label):
        yield SimpleNamespace(arm=lambda name: gripper)

    robot.station.holding_lease = lease
    if failure:
        with pytest.raises(RobotNotReady, match="Restart RUA|motor 6 trip"):
            asyncio.run(check_gripper(robot))
    else:
        asyncio.run(check_gripper(robot))
    assert [c.args[0] for c in gripper.set_gripper.await_args_list] == expected
    arm.disable.assert_awaited_once()


def test_wrong_mac_wrist_feed(monkeypatch):
    monkeypatch.setattr("sys.platform", "darwin")
    robot, arm = station(.07, wrist_size=(1280, 720))
    assert any("wrist camera" in p for p in asyncio.run(robot.check()))
    arm.enable.assert_not_awaited()


def test_mac_profile_changes_only_port_and_uses_unique_ids():
    profile = PROFILE.read_text()
    expected = tomllib.loads(profile)
    follower = expected["feetech"]["calibration_ids"]["arm"]
    ids = {"stand": "0x1234", "wrist": "0x5678"}
    mac, stand, wrist = prepare(profile, follower, "/dev/tty.usbmodem1", ids)
    expected["feetech"]["ports"]["arm"] = "/dev/cu.usbmodem1"
    assert tomllib.loads(mac) == expected
    assert (stand, wrist) == ("0x1234", "0x5678")
    with pytest.raises(ValueError, match="FOLLOWER_ID"):
        prepare(profile, "different_robot", "/dev/cu.usbmodem1", ids)
    for bad in ([], {}, {"stand": "1", "wrist": "0"}, dict(ids, wrist=stand)):
        with pytest.raises(ValueError, match="MACOS_CAMERA_IDS"):
            prepare(profile, follower, "/dev/cu.usbmodem1", bad)


def test_mismatch_hint_only_names_the_affected_joint():
    msg = ("Startup hold goals differ from measured positions: measured=[2043, 1058, 3087, 2129, 2061, 5741], "
           "goals=[2043, 1058, 3087, 2129, 2061, 3044]")
    assert "gripper (motor 6)" in startup_hint(msg)
    assert "shoulder" not in startup_hint(msg)
    assert "shoulder_lift" in startup_hint(msg.replace("1058", "1057", 1).replace("5741", "3044"))
    assert startup_hint("Startup hold goals differ") == ""
