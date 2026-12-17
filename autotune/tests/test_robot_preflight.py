import asyncio
import time
import tomllib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import cv2
import numpy as np
import pytest

from autotune.tests.station_sdk import requires_station
from autotune.paths import PROFILE
from autotune.robot.robot import Observation, Robot, RobotNotReady, Session, startup_hint, stationary_view
from autotune.robot.sensing.wrist import wrist_frame_problem
from autotune.robot.station.check_gripper import check_gripper
from autotune.robot.station.macos import prepare
from autotune.robot.units import Units


def station(opening, fault=None, stand_size=(1280, 720), wrist_size=(640, 480)):
    state = SimpleNamespace(mode="disabled", active_trip=None, interlocks=[], fault=fault, gripper_opening=opening)
    arm = SimpleNamespace(state=AsyncMock(return_value=state), enable=AsyncMock())
    frames = {name: cv2.imencode(".jpg", np.zeros(size[::-1], dtype=np.uint8))[1].tobytes()
              for name, size in (("stand", stand_size), ("wrist", wrist_size))}
    def camera_jpeg(name):
        return SimpleNamespace(jpeg=frames[name], captured_at_unix_ns=time.time_ns())
    client = SimpleNamespace(arm=lambda name: arm, camera_jpeg=AsyncMock(side_effect=camera_jpeg))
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


@pytest.mark.parametrize("timestamp", [None, 1])
def test_preflight_rejects_cached_or_undated_wrist_frames(timestamp):
    robot, arm = station(.4)
    capture = robot.station.camera_jpeg.side_effect

    def cached_frame(name):
        frame = capture(name)
        if name == "wrist":
            frame.captured_at_unix_ns = timestamp
        return frame

    robot.station.camera_jpeg.side_effect = cached_frame
    assert asyncio.run(robot.check()) == ["stale or undated wrist image"]
    arm.enable.assert_not_awaited()


def test_green_fill_rejected_but_green_objects_are_allowed():
    image = np.full((480, 640, 3), (1, 135, 0), np.uint8)
    image[:3] = 200  # a small band of surviving pixels in an otherwise broken frame
    assert wrist_frame_problem(image) == "solid-green wrist image"
    assert wrist_frame_problem(cv2.imencode(".jpg", image)[1].tobytes())
    image[100:200, 80:500] = (30, 20, 180)
    assert wrist_frame_problem(image) is None
    assert wrist_frame_problem(b"not a jpeg")


def test_solid_green_wrist_blocks_preflight():
    robot, arm = station(.4)
    green = np.full((480, 640, 3), (0, 255, 0), np.uint8)
    robot.station.camera_jpeg.side_effect = [
        cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))[1].tobytes(),
        cv2.imencode(".jpg", green)[1].tobytes()]
    assert asyncio.run(robot.check()) == ["solid-green wrist image"]
    arm.enable.assert_not_called()


def test_recovery_restarts_after_green_and_never_counts_a_cached_jpeg_twice(monkeypatch):
    robot, arm = station(.4)
    robot.station.lease_lost = asyncio.Event()
    state = arm.state.return_value
    state.mode, state.active_command = "holding", None
    green = np.full((48, 64, 3), (1, 135, 0), np.uint8)
    good = green.copy()
    good[:20] = 150
    frames = iter([green, good, None, green, good, good])
    previous = None

    async def observe():
        nonlocal previous
        image = next(frames)
        if image is not None:
            now = time.time_ns()
            previous = Observation(now, np.zeros(5), .4, {"wrist": image}, {"stand": now, "wrist": now})
        return previous

    robot.observe = AsyncMock(side_effect=observe)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    view = asyncio.run(stationary_view(Session(robot, None, None)))
    assert robot.observe.await_count == 6 and view.images["wrist"] is good


def test_persistent_green_times_out_and_fault_snapshot_never_waits(monkeypatch):
    robot, arm = station(.4)
    robot.station.lease_lost = asyncio.Event()
    state = arm.state.return_value
    state.mode, state.active_command = "holding", None
    green = np.full((48, 64, 3), (1, 135, 0), np.uint8)
    robot.observe = AsyncMock(return_value=Observation(time.time_ns(), np.zeros(5), .4, {"wrist": green}))
    session = Session(robot, None, None)
    monkeypatch.setattr("autotune.robot.robot.WRIST_RECOVERY_S", .02)
    with pytest.raises(RobotNotReady, match="solid-green"):
        asyncio.run(stationary_view(session, allow_recovery=False))
    arm.state.assert_not_called()
    with pytest.raises(RobotNotReady, match="did not recover"):
        asyncio.run(stationary_view(session))
    arm.enable.assert_not_called()


@requires_station
def test_returning_jpegs_do_not_override_a_wrist_interlock():
    robot, arm = station(.4)
    robot.station.lease_lost = asyncio.Event()
    state = arm.state.return_value
    state.mode, state.active_command = "holding", None
    state.interlocks = [SimpleNamespace(kind="required_camera_unavailable", camera="wrist")]
    state.measured_joints = [0.] * 5
    def feedback():
        state.sampled_unix_nano = time.time_ns()
        return state

    arm.state.side_effect = feedback
    calls = []

    async def wait(request, name, milliseconds):
        calls.append(name)
        if len(calls) == 2:
            state.interlocks = []
        return SimpleNamespace(root=SimpleNamespace(status="observation_captured"))

    lease = SimpleNamespace(wait_for_observation=wait)
    view = asyncio.run(stationary_view(Session(robot, lease, None)))
    assert calls == ["arm", "arm"] and not view.wrist_blocked
    arm.enable.assert_not_called()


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
