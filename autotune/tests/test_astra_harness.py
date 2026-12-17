"""Offline tests of Astra's model-facing boundary. No lease, model call or robot required."""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import cv2
import numpy as np
import pytest

from autotune.tests.station_sdk import require_station_module

require_station_module()

from hebbian_rua import RobotToolCall, RobotToolResult
from hebbian_rua.client.llm.types import RobotObservation
from scipy.spatial.transform import Rotation

from autotune.policies.vlm import controller
from autotune.policies.vlm.tools import locate, sequence
from autotune.robot.sensing.camera_model import CameraModel


def call(name, **args):
    return RobotToolCall("id-" + name, name, args)


def move(x=200, y=0, z=80, speed=25):
    return {"goal": {"position_mm": [x, y, z], "orientation": {"approach": "down", "jaw_yaw_degrees": 0}},
            "max_joint_speed_degrees_per_second": speed}


CLOSE = {"gripper_opening": 0}
OPEN = {"gripper_opening": 1}


@pytest.mark.parametrize("steps", [
    [move(z=25), CLOSE, move(z=170)], [CLOSE, move()], [move(), CLOSE],
    [{**move(), **CLOSE}], [OPEN, CLOSE],
    [{**move(), "waypoints": [{"at": move(z=30)["goal"], **CLOSE}]}],
    [{**move(), **OPEN, "waypoints": [{"at": move()["goal"], "gripper_opening": .6}]}],
])
def test_close_must_be_its_own_turn(steps):
    with pytest.raises(ValueError, match="clos"):
        sequence.check_steps(steps, .85, None)


def test_recovery_can_open_while_moving_and_approach_can_have_several_steps():
    assert sequence.check_steps([{**move(), **OPEN}, move(z=50)], .35, None) == [
        move()["goal"], move(z=50)["goal"]]
    assert sequence.check_steps([CLOSE], .85, None) == []


def gripper_result(kind, *, opening=0):
    # RUA's raw SI payload for the single gripper-only step.
    grip = {"kind": kind, "measured_angle_radians": .044 if kind == "stopped_short" else .031}
    phase = {"kind": "finished", "completion": {"outcome": "completed", "gripper": grip},
             "achieved": {"position": [.2, 0, .025]}}
    result = {"steps": [[{"record": {"label": "set_gripper", "phase": phase}}]]}
    return RobotToolResult(call("action_sequence", steps=[{"gripper_opening": opening}]), "done",
                           is_error=False, data=result)


def test_probe_requires_measured_lift_and_keeps_thin_tape_eligible():
    grip = sequence.after_gripper(gripper_result("stopped_short"), .9)
    assert "possible contact" in grip.message(.029, .025).lower()
    assert "verify" in grip.message(.029, .060).lower()
    assert sequence.check_steps([move(z=55)], .029, grip)
    assert sequence.check_steps([OPEN], .029, grip) == []
    for steps in ([move(z=180)], [move(x=250)], [move(speed=100)], [move(z=20)],
                  [move(), move()], [{**move(), "waypoints": [{"at": move(z=200)["goal"]}]}]):
        with pytest.raises(ValueError, match="lift"):
            sequence.check_steps(steps, .029, grip)


def test_empty_close_calls_for_realigning_and_does_not_allow_carry():
    grip = sequence.after_gripper(gripper_result("reached"), .85)
    assert "empty" in grip.message(.01, .025).lower()
    with pytest.raises(ValueError, match="lift"):
        sequence.check_steps([move(x=100, y=300, z=220)], .01, grip)
    assert sequence.after_gripper(gripper_result("reached", opening=1), .01) is None
    assert sequence.after_gripper(gripper_result("reached", opening=.8), .95) is None


@pytest.mark.parametrize("step_speed,pose_speed", [
    (None, None), (18, 90), (90, 18), (True, None), (None, float("nan")),
])
def test_probe_speed_is_bounded_at_both_levels(step_speed, pose_speed):
    grip = sequence.after_gripper(gripper_result("stopped_short"), .9)
    step = move(z=60, speed=step_speed)
    step["goal"]["max_joint_speed_degrees_per_second"] = pose_speed
    with pytest.raises(ValueError, match="lift"):
        sequence.check_steps([step], .32, grip)
    step["max_joint_speed_degrees_per_second"] = None
    step["goal"]["max_joint_speed_degrees_per_second"] = 18
    assert sequence.check_steps([step], .32, grip) == [step["goal"]]


def projections(*errors_mm):
    return {"results": [{"answer": {"status": "projected", "projection": {
        "outcome": {"kind": "projected", "pose": {"position_error_meters": e/1000,
                    "orientation_error_radians": .002}, "within_tolerance": e < 1}
    }}} for e in errors_mm]}


def test_preview_distinguishes_millimetre_adjustments_from_large_misses():
    sequence.check_preview(projections(.82, 1.7), 2)
    with pytest.raises(ValueError, match="55.8"):
        sequence.check_preview(projections(1.2, 55.8), 2)
    for malformed in (None, {"results": []}, {"results": [{"answer": {"status": "refused"}}]},
                      projections(float("nan"))):
        with pytest.raises(ValueError):
            sequence.check_preview(malformed, 1)


def scene():
    # Pinhole looking straight down, then rotated 8 degrees about world Z.
    k = np.array([[400., 0, 320], [0, 400., 240], [0, 0, 1.]])
    model = CameraModel(k, np.zeros(5), np.array([np.pi, 0., 0.]), np.array([-.3, 0, .5]), 640, 480)
    marker = np.array([.20, 0, .1])
    target = np.array([.18, .075, .035])
    actual = model.R @ Rotation.from_euler("z", 8, degrees=True).as_matrix()
    shifted = CameraModel(k, np.zeros(5), cv2.Rodrigues(actual)[0], -actual @ model.center_world, 640, 480)
    marker_px, pixel = shifted.project([marker, target])
    image = np.full((480, 640, 3), 120, np.uint8)
    cv2.circle(image, tuple(np.rint(marker_px).astype(int)), 8, (0, 0, 255), -1)
    # Second red object, much larger than the marker.
    cv2.circle(image, tuple(np.rint(pixel).astype(int)), 18, (0, 0, 255), -1)
    quat = Rotation.from_euler("x", 180, degrees=True)
    tool = dict(position=(marker - quat.apply(locate.MARKER_M)).tolist(), quaternion=quat.as_quat().tolist())
    arm = dict(arm="arm", mode="holding", sampled_unix_nano="1000000000", tool=tool, gripper_opening=.85)
    jpeg = cv2.imencode(".jpg", image)[1].tobytes()
    args = dict(x_px=pixel[0], y_px=pixel[1], height_m=target[2], fixed_jaw_px=marker_px.tolist())
    return model, locate.StandView(jpeg, arm, 1_000_000_000), args, target


def test_locate_uses_paired_frame_and_rotated_marker_without_changing_calibration():
    model, view, args, target = scene()
    before = json.dumps(model.to_json())
    result = locate.locate(model, view, call("locate", **args))
    assert not result.is_error, result.text
    assert np.linalg.norm(result.data["raw_xyz_m"] - target) > .015
    assert np.linalg.norm(np.array([result.data[k] for k in "xyz"]) - target) < .002
    assert "position_mm" in result.text and result.cameras["stand_marked"]
    assert json.dumps(model.to_json()) == before
    args.pop("fixed_jaw_px")
    raw = locate.locate(model, view, call("locate", **args))
    assert "unchecked" in raw.text and raw.data["raw_xyz_m"] == [raw.data[k] for k in "xyz"]


@pytest.mark.parametrize("problem", [
    "missing", "hidden", "moving", "wrong_blob", "stale", "outside", "nonfinite", "height", "resolution",
])
def test_unreliable_locate_does_not_supply_motion_coordinates(problem):
    model, view, args, _ = scene()
    if problem == "missing":
        view = None
    elif problem == "stale":
        view.arm["sampled_unix_nano"] = "800000000"
    elif problem == "hidden":
        args["fixed_jaw_px"] = [120, 90]
    elif problem == "moving":
        view.arm["mode"] = "moving"
    elif problem == "wrong_blob":
        args["fixed_jaw_px"] = [args["x_px"], args["y_px"]]
    elif problem == "outside":
        args["y_px"] = 480
    elif problem == "nonfinite":
        args["x_px"] = float("nan")
    elif problem == "height":
        args["height_m"] = 35
    else:
        model.width = 320
    result = locate.locate(model, view, call("locate", **args))
    assert result.is_error and not result.cameras and "position_mm" not in result.text


def test_finite_but_inaccurate_lens_inversion_is_rejected():
    model, view, args, _ = scene()
    model.dist[0] = -.5
    args.update(x_px=5, y_px=5)
    result = locate.locate(model, view, call("locate", **args))
    assert result.is_error and "lens" in result.text


def harness():
    tools = object.__new__(controller.AstraTools)
    tools.arm, tools.cameras = "arm", ["stand", "wrist"]
    tools.opening = .85
    actions = []
    tools.log = SimpleNamespace(action=lambda **kwargs: actions.append(kwargs), append=lambda *_: None)
    return tools, actions


def capture(stand_ns=120, wrist_ns=120, *, wrist_jpeg=None, **state):
    from hebbian_rua.client.llm.robot_tools import CapturedObservation
    arm = dict(arm="arm", mode="holding", gripper_opening=.85, sampled_unix_nano="125",
               tool={"position": [.2, 0, .025]})
    arm.update(state)
    frames = {k: SimpleNamespace(jpeg=f"{k}{v}".encode(), captured_at_unix_ns=v)
              for k, v in (("stand", stand_ns), ("wrist", wrist_ns))}
    frames["wrist"].jpeg = wrist_jpeg if wrist_jpeg is not None else jpg(wrist_image())
    obs = RobotObservation("test", {k: f.jpeg for k, f in frames.items()}, data={"arms": [arm]},
                           revisions={"arm": 11})
    return CapturedObservation(obs, frames)


def test_wait_for_both_cameras_and_settled_state_before_lift(monkeypatch):
    tools, _ = harness()
    tools.grasp = sequence.after_gripper(gripper_result("stopped_short"), .85)
    tools.fresh_after_ns = 100
    frames = [capture(stand_ns=90), capture(wrist_ns=95), capture(sampled_unix_nano="80"),
              capture(mode="moving"), capture(gripper_opening=.03), capture(tool={"position": [.2, 0, .05]})]
    read = AsyncMock(side_effect=frames)
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", read)
    ob = asyncio.run(tools.capture()).observation
    assert read.await_count == 5 and "Possible contact" in ob.text
    assert tools.grasp is not None and tools.fresh_after_ns is None
    assert tools.stand_view.jpeg == ob.cameras["stand"]
    assert tools.opening == .03 and ob.revisions == {"arm": 11}
    ob = asyncio.run(tools.capture()).observation
    assert "Tool rose 25 mm" in ob.text and tools.grasp is None


@pytest.mark.parametrize("state", [dict(fault="motor"), dict(active_trip="trip"), dict(mode="faulted"),
                                    dict(gripper_opening=None)])
def test_stop_on_fault_even_when_station_reports_holding(monkeypatch, state):
    tools, _ = harness()
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", AsyncMock(return_value=capture(**state)))
    with pytest.raises(controller.StationFault):
        asyncio.run(tools.capture())


def test_timeout_when_one_camera_freezes(monkeypatch):
    tools, _ = harness()
    tools.fresh_after_ns = 100
    monkeypatch.setattr(controller, "FRESH_TIMEOUT_S", .05)
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", AsyncMock(return_value=capture(90)))
    with pytest.raises(controller.StationFault, match="fresh"):
        asyncio.run(tools.capture())
    assert tools.fresh_after_ns and tools.stand_view is None


def recovery_harness(**overrides):
    tools, actions = harness()
    state = dict(mode="holding", fault=None, active_trip=None, active_command=None, interlocks=[])
    arm = SimpleNamespace(state=AsyncMock(return_value=SimpleNamespace(**(state | overrides))))
    tools.station = SimpleNamespace(arm=lambda _: arm, lease_lost=asyncio.Event())
    tools.log.append = Mock()
    tools.fresh_after_ns = time.time_ns()
    return tools, actions


@pytest.mark.parametrize("outage", ["frozen", "unavailable", "waiting"])
def test_wrist_reconnect_requires_new_views_and_feedback(monkeypatch, outage):
    tools, actions = recovery_harness()
    monkeypatch.setattr(controller, "FRESH_TIMEOUT_S", .08)
    old = tools.fresh_after_ns - 1
    count = 0

    async def read(*args, **kwargs):
        nonlocal count
        count += 1
        now = time.time_ns()
        if count == 1 and outage == "unavailable":
            raise controller.RequiredCameraUnavailable("wrist")
        if count == 1 and outage == "waiting":
            tools.station.arm("arm").state.return_value.interlocks = [
                SimpleNamespace(kind="required_camera_unavailable", camera="wrist")]
            raise controller.ObservationWaitTimedOut
        if not tools.log.append.called:
            return capture(now, old, sampled_unix_nano=str(now))
        tools.station.arm("arm").state.return_value.interlocks = []
        if tools.log.append.call_count == 1 and not getattr(read, "stale_sent", False):
            read.stale_sent = True
            return capture(old, now, sampled_unix_nano=str(old))
        return capture(now, now, sampled_unix_nano=str(now))

    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", read)
    view = asyncio.run(tools.capture(wait_milliseconds=5000))
    assert "Wrist feed recovered" in view.observation.text
    assert tools.fresh_after_ns is None and not actions and read.stale_sent
    assert view.captures["stand"].captured_at_unix_ns > old
    assert [c.args[1]["event"] for c in tools.log.append.call_args_list] == ["waiting", "recovered"]


def test_astra_requires_two_good_captures_after_last_green_jpeg(monkeypatch):
    tools, actions = recovery_harness()
    tools.fresh_after_ns = None
    green = jpg(np.full((480, 640, 3), (1, 135, 0), np.uint8))
    good = jpg(wrist_image())
    frames = iter([green, good, green, good, good])

    async def read(*args, **kwargs):
        now = time.time_ns()
        return capture(now, now, sampled_unix_nano=str(now), wrist_jpeg=next(frames))

    reader = AsyncMock(side_effect=read)
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", reader)
    view = asyncio.run(tools.capture())
    assert reader.await_count == 5 and not actions
    assert tools.last_wrist == view.observation.cameras["wrist"] == good
    assert "Wrist feed recovered" in view.observation.text


@pytest.mark.parametrize("issue", ["fault", "active_trip", "active_command", "lease", "stand", "timeout"])
def test_wrist_recovery_stops_on_other_problems(monkeypatch, issue):
    tools, actions = recovery_harness()
    monkeypatch.setattr(controller, "WRIST_RECOVERY_S", .02)
    if issue == "lease":
        tools.station.lease_lost.set()
    elif issue == "stand":
        tools.station.arm("arm").state.return_value.interlocks = [
            SimpleNamespace(kind="required_camera_unavailable", camera="stand")]
    elif issue != "timeout":
        setattr(tools.station.arm("arm").state.return_value, issue, "unsafe")
    reader = AsyncMock(side_effect=controller.RequiredCameraUnavailable("wrist"))
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", reader)
    with pytest.raises(controller.StationFault):
        asyncio.run(tools.capture())
    assert reader.await_count == (2 if issue == "timeout" else 1)
    assert not actions and tools.fresh_after_ns and tools.stand_view is None


def motion(*steps):
    return call("action_sequence", steps=list(steps), subgoal="align")


@pytest.mark.parametrize("calls", [
    [motion(move()), motion(move())], [motion(CLOSE), call("observe")],
    [motion(move()), call("locate")], [call("finish", reason="done"), motion(move())],
    [motion(move(), CLOSE, move())], [motion()], [call("action_sequence", steps=[OPEN])],
])
def test_rejected_batch_has_no_motion_or_training_events(monkeypatch, calls):
    tools, actions = harness()
    dispatch = AsyncMock()
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "execute", dispatch)
    results = asyncio.run(tools.execute(calls))
    assert [r.call for r in results] == calls and all(r.is_error for r in results)
    assert not controller.rua_agent.must_stop_after_tools(results)
    assert not dispatch.called and not actions and not tools.finish_reason


@pytest.mark.parametrize("error_mm", [1.7, 55.8])
def test_preview_before_execution_preserves_revisions_and_requested_poses(monkeypatch, error_mm):
    tools, actions = harness()
    seen = []
    waypoint = move(z=90)["goal"]
    proposed = motion({**move(z=75), "waypoints": [{"at": waypoint}]}, move(z=50))

    async def dispatch(self, calls, wrap=None, **kwargs):
        c, = calls
        seen.append(c)
        assert kwargs["expected_revisions"] == {"arm": 23}
        if c.name == "preview_pose":
            return [RobotToolResult(c, "preview", is_error=False, data=projections(.5, error_mm, 0))]
        return [RobotToolResult(c, "ok", is_error=False, data={"steps": [[{}]]})]

    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "execute", dispatch)
    result, = asyncio.run(tools.execute([proposed], expected_revisions={"arm": 23}))
    assert seen[0].arguments["poses"] == [{"pose": pose} for pose in (
        waypoint, move(z=75)["goal"], move(z=50)["goal"])]
    if error_mm == 55.8:
        assert result.is_error and len(seen) == 1 and not actions and tools.fresh_after_ns is None
    else:
        assert not result.is_error and len(seen) == 2 and tools.fresh_after_ns
        assert seen[1].arguments == {"steps": proposed.arguments["steps"]}
        assert [a["subgoal"] for a in actions] == ["align"]


def test_preview_interruption_is_not_converted_to_retry(monkeypatch):
    tools, actions = harness()
    interrupted = RobotToolResult(call("preview_pose"), "lost", True, interrupted=True, data="unknown")
    dispatch = AsyncMock(return_value=[interrupted])
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "execute", dispatch)
    proposed = motion(move())
    result, = asyncio.run(tools.execute([proposed]))
    assert result.call == proposed and controller.rua_agent.must_stop_after_tools([result])
    assert dispatch.await_count == 1 and not actions


def test_time_expired_after_read_only_preview_never_dispatches_motion(monkeypatch):
    tools, actions = harness()

    async def preview(*args, **kwargs):
        tools.deadline = 0
        return [RobotToolResult(call("preview_pose"), "ok", False, data=projections(0))]

    dispatch = AsyncMock(side_effect=preview)
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "execute", dispatch)
    with pytest.raises(TimeoutError):
        asyncio.run(tools.execute([motion(move())]))
    assert dispatch.await_count == 1 and not actions


@pytest.mark.parametrize("evidence", [None, "held", {}, {"wrist": "block"}, {"stand": "above", "wrist": " "}])
def test_transport_requires_both_views_after_lift(monkeypatch, evidence):
    tools, actions = harness()
    tools.needs_retention_check = True
    dispatch = AsyncMock()
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "execute", dispatch)
    proposed = call("action_sequence", steps=[move(z=140)], subgoal="carry", held_evidence=evidence)
    result, = asyncio.run(tools.execute([proposed]))
    assert result.is_error and "held_evidence" in result.text
    assert not actions and not dispatch.called and tools.needs_retention_check


@pytest.mark.parametrize("held", [True, False])
def test_retention_evidence_stays_local_and_empty_gripper_can_reopen(monkeypatch, held):
    tools, actions = harness()
    tools.grasp = sequence.after_gripper(gripper_result("stopped_short"), .85)
    # Identical gripper opening with and without a retained object.
    close_jpeg = jpg(cv2.add(wrist_image(), (12, 12, 12, 0)))
    images = [capture(gripper_opening=.34, wrist_jpeg=close_jpeg), wrist_capture(wrist_image())]
    if held:
        images.append(wrist_capture(wrist_image()))
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", AsyncMock(side_effect=images))
    asyncio.run(tools.capture())
    view = asyncio.run(tools.capture()).observation
    assert view.cameras["wrist_at_close"] == close_jpeg
    assert view.cameras["wrist"] == jpg(wrist_image()) and "held_evidence" in view.text
    assert tools.needs_retention_check
    evidence = {"stand": "block fully off table", "wrist": "block stays against red finger"}
    steps = [move(z=150)] if held else [OPEN]

    async def dispatch(self, calls, *args, **kwargs):
        c, = calls
        if c.name == "preview_pose":
            return [RobotToolResult(c, "preview", False, data=projections(0))]
        assert c.arguments == {"steps": steps}
        return [RobotToolResult(c, "ok", False, data={"steps": [[{}]]})]

    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "execute", dispatch)
    proposed = call("action_sequence", subgoal="carry", steps=steps, held_evidence=evidence) if held else motion(OPEN)
    result, = asyncio.run(tools.execute([proposed]))
    assert not result.is_error and not tools.needs_retention_check
    assert actions[0]["arguments"].get("held_evidence") == (evidence if held else None)


def wrist_image():
    image = np.full((480, 640, 3), 146, np.uint8)
    cv2.fillConvexPoly(image, np.array([[218, 452], [269, 382], [299, 382], [292, 479]]),
                       (15, 15, 205))
    return image


def jpg(image):
    return cv2.imencode(".jpg", image)[1].tobytes()


def wrist_capture(image, age=0, **state):
    frame = capture(wrist_ns=time.time_ns() - age, gripper_opening=.34, tool={"position": [.2, 0, .062]}, **state)
    frame.captures["wrist"].jpeg = frame.observation.cameras["wrist"] = jpg(image)
    return frame


def test_wrist_change_metric_handles_exposure_and_detects_movement():
    from autotune.policies.vlm.tools.wrist import changed_fraction

    im = wrist_image()
    shifted = cv2.add(im, (25, 20, 17, 0))
    assert changed_fraction(jpg(im), jpg(shifted)) < .01
    cv2.rectangle(shifted, (280, 185), (510, 400), (51, 50, 50), -1)
    assert changed_fraction(jpg(im), jpg(shifted)) > controller.WRIST_CHANGE_LIMIT
    for bad in (b"corrupt", b"", jpg(shifted[:320])):
        with pytest.raises(ValueError):
            changed_fraction(jpg(im), bad)


@pytest.mark.parametrize("first_carry", [True, False])
def test_changed_wrist_vetoes_carry_even_with_model_evidence(monkeypatch, first_carry):
    tools, actions = harness()
    image = wrist_image()
    tools.needs_retention_check = first_carry
    tools.wrist_at_close = tools.last_wrist = jpg(image)
    cv2.rectangle(image, (280, 185), (510, 400), (51, 50, 50), -1)
    checks = []
    tools.log.append = lambda name, record: checks.append((name, record))
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", AsyncMock(return_value=wrist_capture(image)))
    dispatch = AsyncMock(return_value=[RobotToolResult(call("preview_pose"), "ok", False, data=projections(0))])
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "execute", dispatch)
    proposed = call("action_sequence", subgoal="carry", steps=[move(z=140)],
                    held_evidence={"stand": "above", "wrist": "between fingers"})
    result, = asyncio.run(tools.execute([proposed]))
    assert result.is_error and "wrist view changed" in result.text
    assert dispatch.await_count == 1 and not actions and tools.needs_retention_check
    assert checks[0][0] == "carry_checks.jsonl" and checks[0][1]["recheck"]
    assert controller.rua_agent.next_observation_revisions({"arm": 1}, [result]) is None


@pytest.mark.parametrize("bad", ["frozen", "fault", "moving", "interlock", "missing"])
def test_unsafe_carry_view_stops_attempt(monkeypatch, bad):
    tools, _ = harness()
    tools.last_wrist = jpg(wrist_image())
    state = {"fault": dict(fault="load"), "moving": dict(mode="moving"),
             "interlock": dict(interlocks=["missing camera"])}.get(bad, {})
    frame = wrist_capture(wrist_image(), age=1_000_000_000 if bad == "frozen" else 0, **state)
    if bad == "missing":
        frame.captures.pop("wrist")
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", AsyncMock(return_value=frame))
    with pytest.raises(controller.StationFault):
        asyncio.run(tools._check_carry_view("id"))


def test_wrist_guide_is_object_independent_and_keeps_the_original_observation(monkeypatch):
    tools, _ = harness()
    raw = capture(tool=dict(position=[.32, -.07, .055], quaternion=[1, 0, 0, 0]))
    image = wrist_image()
    original = jpg(image)
    raw.observation.cameras["wrist"] = original
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", AsyncMock(return_value=raw))
    obs = asyncio.run(tools.capture()).observation
    assert obs.cameras["wrist"] == original and "wrist_sweep" not in raw.observation.cameras
    assert obs.cameras["stand"] == raw.observation.cameras["stand"]
    assert "wrist_sweep" in obs.text and "purple" not in obs.text
    crop = cv2.imdecode(np.frombuffer(obs.cameras["wrist_sweep"], np.uint8), cv2.IMREAD_COLOR)
    assert crop.shape == (240, 480, 3)
    # The crop starts at (160, 240). The tip is near (300, 380) in the original.
    assert np.count_nonzero(crop[135:150, 170:, 2] > 200) > 150
    assert np.abs(crop[:100].astype(float) - 146).max() < 5


@pytest.mark.parametrize("problem", ["changed_mount", "hidden", "closed", "high", "tilted", "size", "jpeg"])
def test_wrist_guide_abstains_on_unreliable_views(problem):
    from autotune.policies.vlm.tools.wrist import guide

    arm = dict(gripper_opening=.95, tool=dict(position=[.32, -.07, .055], quaternion=[1, 0, 0, 0]))
    image = wrist_image()
    assert guide(jpg(image), arm)
    if problem == "changed_mount":
        image = np.roll(image, -35, axis=1)
    elif problem == "hidden":
        image[365:430] = 0
    elif problem == "closed":
        arm["gripper_opening"] = .2
    elif problem == "high":
        arm["tool"]["position"][2] = .25
    elif problem == "tilted":
        arm["tool"]["quaternion"] = [0, 0, 0, 1]
    elif problem == "size":
        image = image[:400]
    assert guide(b"broken" if problem == "jpeg" else jpg(image), arm) is None


def test_multiple_closes_cannot_skip_the_test_lift():
    pending = sequence.after_gripper(gripper_result("stopped_short"), .32)
    with pytest.raises(ValueError, match="lift"):
        sequence.check_steps([CLOSE], .03, pending)


def test_live_recovery_from_empty_close_to_measured_test_lift(monkeypatch):
    # The second physical trial missed, reopened, then requested a lift to
    # 84 mm. The actual rise was only 30 mm. Use measured height throughout.
    tools, actions = harness()
    closes = iter([("reached", .0316), ("stopped_short", .0342)])

    async def execute(self, calls, *args, **kwargs):
        c, = calls
        if c.name == "preview_pose":
            return [RobotToolResult(c, "preview", False, data=projections(0))]
        step, = c.arguments["steps"]
        if "gripper_opening" in step:
            kind, z = next(closes) if step["gripper_opening"] == 0 else ("reached", .0316)
            data = gripper_result(kind).data
            data["steps"][0][0]["record"]["phase"]["achieved"]["position"] = [.356, -.025, z]
        else:
            data = {"steps": [[{}]]}
        return [RobotToolResult(c, "ok", False, data=data)]

    async def observe(self, *args, **kwargs):
        opening, z = next(samples)
        stamp = self.fresh_after_ns
        return capture(stamp, stamp, sampled_unix_nano=str(stamp), gripper_opening=opening,
                       tool={"position": [.348, -.025, z]})

    samples = iter([(.008, .0316), (.982, .0316), (.982, .0342), (.322, .0342), (.322, .0642)])
    monkeypatch.setattr(controller, "SETTLE_NS", 0)
    monkeypatch.setattr(controller, "LIFT_SETTLE_NS", 0)
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", observe)
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "execute", execute)

    async def run():
        async def act(step):
            result, = await tools.execute([motion(step)])
            assert not result.is_error, result.text
            return (await tools.capture()).observation

        assert "Likely empty" in (await act(CLOSE)).text
        await act(OPEN)
        assert tools.grasp is None and tools.wrist_at_close is None
        await act(move(351, -24, 23))
        assert "Possible contact" in (await act(CLOSE)).text
        view = await act(move(355, -25, 84, 18))
        assert "Tool rose 30 mm" in view.text and "wrist_at_close" in view.cameras
        result, = await tools.execute([motion(move(322, -24, 259))])
        assert result.is_error and "held_evidence" in result.text
        assert len(actions) == 5

    asyncio.run(run())


def test_post_lift_observation_waits_for_a_delayed_slip(monkeypatch):
    tools, actions = harness()
    tools.grasp = sequence.after_gripper(gripper_result("stopped_short"), .9)
    tools.wrist_at_close = b"before"
    step = motion(move(z=65))
    preview = RobotToolResult(call("preview_pose"), "ok", False, data=projections(0))
    moved = RobotToolResult(step, "ok", False, data={"steps": [[{}]]})
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "execute", AsyncMock(side_effect=[[preview], [moved]]))
    asyncio.run(tools.execute([step]))
    finished = actions[0]["finished_ns"]
    assert tools.fresh_after_ns == finished + 500_000_000

    def frame(dt):
        t = finished + dt
        return capture(t, t, sampled_unix_nano=str(t), gripper_opening=.37, tool={"position": [.2, 0, .055]})

    # Both observations report the same opening. The early image still shows the block.
    read = AsyncMock(side_effect=[frame(150_000_000), frame(530_000_000)])
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", read)
    result = asyncio.run(tools.capture())
    ob = result.observation
    assert read.await_count == 2
    assert result.captures["wrist"].captured_at_unix_ns == finished + 530_000_000
    assert ob.cameras["wrist_at_close"] == b"before"


@pytest.mark.parametrize("seconds, expected_turns", [(None, 90), (180, 90), (6, 3)])
def test_astra_stops_at_deadline_even_after_sixty_turns(monkeypatch, seconds, expected_turns):
    import openai
    from hebbian_rua.client.llm import openai as adapter

    session = Mock(outcome={})
    session.robot.camera_model = None
    tools = SimpleNamespace(context=AsyncMock(return_value={}), finish_reason=None, sequence_number=0)
    monkeypatch.setattr(controller, "AstraTools", Mock(return_value=Mock(map_tools=lambda _: tools)))
    result = RobotToolResult(call("observe"), "ok", is_error=False, data={})
    execute = AsyncMock(return_value=SimpleNamespace(messages=[], results=[result]))
    observe = AsyncMock(return_value=SimpleNamespace(message={}, revisions={}))
    monkeypatch.setattr(adapter, "OpenAIRobotTools", lambda _: SimpleNamespace(
        tools=[], observe=observe, execute=execute))
    client = AsyncMock()
    create = AsyncMock(return_value=SimpleNamespace(id="response"))
    client.__aenter__.return_value = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: client)
    monkeypatch.setattr(controller, "openai_api_key", lambda: "unused")
    # Each completed turn takes two simulated seconds. Leave asyncio's clock alone.
    monkeypatch.setattr(controller, "time", Mock(wraps=time, monotonic=lambda: 2 * execute.await_count))

    astra = controller.AstraController(demo=True)
    attempt = asyncio.run(astra.attempt(session, "lift", seconds))
    assert attempt.stopped_by == "time_limit", attempt.report
    assert attempt.details["turns"] == create.await_count == execute.await_count == expected_turns


def test_fault_preempts_another_model_turn(monkeypatch):
    astra = controller.AstraController()

    async def fault(session, goal, deadline, details):
        details["turns"] = 13
        raise controller.StationFault("gripper tripped")

    monkeypatch.setattr(astra, "_run", fault)
    result = asyncio.run(astra.attempt(None, "grasp"))
    assert result.stopped_by == "fault" and result.details["turns"] == 13
    assert "gripper tripped" in result.report


@pytest.mark.parametrize("release_error, measured", [(False, .34), (True, .91)])
@pytest.mark.parametrize("inherited", [False, True])
def test_unconfirmed_release_stops_withdrawal_and_keeps_parking_blocked(monkeypatch, release_error, measured, inherited):
    tools, _ = harness()
    tools.trial_outcome = {}
    if inherited:
        tools.forced_subgoal = "place the red tape in the clear bin"
    else:
        tools.wrist_at_close = jpg(wrist_image())
    tools.opening = .34
    tools.position_mm = (155, -226, 48)
    frame = capture(10**20, 10**20, sampled_unix_nano=str(10**20), gripper_opening=measured)
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", AsyncMock(return_value=frame))
    monkeypatch.setattr(controller, "SETTLE_NS", 0)

    async def execute(self, calls, *args, **kwargs):
        assert self.trial_outcome["withdrawal_pending"]
        return [RobotToolResult(calls[0], "release", release_error, data={"steps": [[{}]]})]

    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "execute", execute)
    asyncio.run(tools.execute([motion(OPEN)]))
    with pytest.raises(controller.StationFault, match="opening unconfirmed"):
        asyncio.run(tools.capture())
    assert tools.trial_outcome["withdrawal_pending"]


@pytest.mark.parametrize("goal", [None, "place the red tape in the clear bin", "place the red tape at (0.14, 0.31)"])
def test_low_release_blocks_lateral_motion_and_parking_until_measured_clear(monkeypatch, goal):
    tools, actions = harness()
    tools.trial_outcome = {}
    tools.forced_subgoal = goal
    tools.demo = bool(goal and " in " in goal)
    if not goal:
        tools.wrist_at_close = jpg(wrist_image())

    def request(step):
        if tools.demo:
            return call("action_sequence", intent="place the tape", steps=[step])
        return motion(step)

    tools.opening = .026
    high = [.1434, .3105, .2164]
    low = [.144, .3121, .1169]
    def sample(tip, opening):
        return capture(10**20, 10**20, sampled_unix_nano=str(10**20), gripper_opening=opening,
                       tool=dict(position=tip, quaternion=[-.2383, .8404, .3975, .281]))
    samples = [sample(high, .026), sample(low, .026), sample(low, .88),
               sample([.144, .311, .124], .88), sample(high, .88)]
    read = AsyncMock(side_effect=samples)
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "capture", read)
    monkeypatch.setattr(controller, "SETTLE_NS", 0)

    async def execute(self, calls, *args, **kwargs):
        c, = calls
        data = projections(0) if c.name == "preview_pose" else {"steps": [[{}]]}
        return [RobotToolResult(c, "ok", False, data=data)]

    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "execute", execute)

    async def run():
        await tools.capture()
        await tools.capture()
        mixed, = await tools.execute([request({**move(), **OPEN})])
        assert mixed.is_error and not actions
        release, = await tools.execute([request(OPEN)])
        assert not release.is_error and tools.trial_outcome.get("withdrawal_pending")
        ob = (await tools.capture()).observation
        assert "withdraw" in ob.text
        if not goal:
            assert "216.4" in ob.text
        for step in (move(235, 0, 130), move(144, 312, 110), move(144, 312, 216, 72)):
            rejected, = await tools.execute([request(step)])
            assert rejected.is_error and len(actions) == 1
        for cleared in [False, True]:
            result, = await tools.execute([request(move(143, 311, 216, 18))])
            assert not result.is_error
            await tools.capture()
            assert (tools.withdrawal is None) == cleared
            assert ("withdrawal_pending" not in tools.trial_outcome) == cleared

    asyncio.run(run())
