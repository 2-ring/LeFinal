import asyncio
from types import SimpleNamespace

import numpy as np

from autotune.tests.station_sdk import requires_station
from autotune.policies.vla.stream import JointStream


class FakeLease:
    def __init__(self, fail_after=None):
        self.log, self.fail_after = [], fail_after

    async def send(self, arm, command, operation_id):
        await asyncio.sleep(0.002)
        self.log.append(("open", 0, command.joints[0]))
        record = SimpleNamespace(command_id=str(operation_id), command=SimpleNamespace(kind="joint_stream"))
        return SimpleNamespace(records=[SimpleNamespace(arm=arm, record=record)])

    async def update_stream_goal(self, operation, seq, joints, gripper_opening=None):
        await asyncio.sleep(0.004)
        if self.fail_after is not None and len(self.log) >= self.fail_after:
            raise ConnectionError("relay dropped")
        self.log.append(("goal", seq, joints[0]))
        return object()

    async def stop_arm(self, arm):
        self.log.append(("stop", None, None))


@requires_station
def test_goals_never_step_back_and_keep_alive_resends_the_latest():
    async def run():
        lease = FakeLease()
        sent = []
        stream = JointStream(lease, "arm", 1.0, period=1 / 30, on_send=lambda t, j, g: sent.append(j[0]))
        for k in range(20):
            await stream.send(np.array([k, 0, 0, 0, 0.0]), 0.5)
            if k == 10:
                await asyncio.sleep(0.2)  # "inference": only goal 10 may be resent
        assert await stream.close() is None
        return lease.log, sent

    log, sent = asyncio.run(run())
    seqs = [s for kind, s, _ in log if kind == "goal"]
    values = [v for kind, _, v in log if kind in ("open", "goal")]
    assert all(b > a for a, b in zip(seqs, seqs[1:]))
    assert all(b >= a for a, b in zip(values, values[1:]))
    assert values.count(10) > 1 and log[-1][0] == "stop" and sent == values


@requires_station
def test_keep_alive_failure_surfaces():
    async def run():
        stream = JointStream(FakeLease(fail_after=3), "arm", 1.0, period=1 / 30)
        await stream.send(np.zeros(5), 0.5)
        await stream.send(np.ones(5), 0.5)
        await asyncio.sleep(0.2)
        try:
            await stream.send(np.ones(5) * 2, 0.5)
        except ConnectionError:
            return await stream.close()
        raise AssertionError("keep-alive error was not raised")

    assert "keep-alive failed" in asyncio.run(run())


@requires_station
def test_window_clips_playback_and_discards_late_reply(monkeypatch):
    from types import SimpleNamespace
    from autotune.policies.vla import controller
    from autotune.robot.robot import Observation, Session
    from autotune.robot.units import Units

    clock = SimpleNamespace(now=0.0, monotonic=lambda: clock.now, time=lambda: clock.now,
                            time_ns=lambda: int(clock.now * 1e9))

    async def observe():
        frame = np.zeros((24, 24, 3), dtype=np.uint8)
        return Observation(clock.time_ns(), np.zeros(5), 0.5, {"stand": frame, "wrist": frame})

    async def infer(fn, features, *args, **kwargs):
        clock.now += latency
        return np.tile(features["observation.state"], (30, 1))

    async def sleep(delay):
        clock.now += delay

    monkeypatch.setattr(controller, "time", clock)
    monkeypatch.setattr(controller, "in_daemon_thread", infer)
    monkeypatch.setattr(controller, "asyncio", SimpleNamespace(sleep=sleep, TimeoutError=TimeoutError))
    vla = controller.VLAController()
    vla._molmo = SimpleNamespace(chunk=None)
    for latency, expected in [(0.01, 3), (0.11, 0)]:
        clock.now = 0.0
        robot = SimpleNamespace(arm="arm", units=Units.load(), observe=observe)
        log = SimpleNamespace(append=lambda *args: None, action=lambda **kwargs: None)
        session = Session(robot, FakeLease(), log)
        result = asyncio.run(vla.attempt(session, "test", 0.1))
        assert result.stopped_by == "time_limit"
        assert result.details["streamed_steps"] == expected
        assert bool(getattr(robot, "stopped_stream_id", None)) == bool(expected)


def run_predictions(monkeypatch, predictions, *, problems=None, station=None, green_at=None):
    """Drive the real stream through a fake lease. None denotes a valid prediction."""
    import time
    from dataclasses import replace
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from autotune.policies.vla import controller
    from autotune.policies.vla.safety import BASE_ARTIFACT
    from autotune.robot.robot import Observation, Robot, Session
    from autotune.robot.units import Units

    lease, log = FakeLease(), Mock()
    snapshots = []
    frame = np.zeros((24, 24, 3), dtype=np.uint8)

    async def observe():
        snapshots.append([kind for kind, *_ in lease.log])
        wrist = np.full_like(frame, (1, 135, 0)) if len(snapshots) == green_at else frame
        return Observation(time.time_ns(), np.zeros(5), 0.5, {"stand": frame, "wrist": wrist})

    async def infer(fn, features, *args, **kwargs):
        actions = np.tile(features["observation.state"], (30, 1))
        actions[:, 0] += 10  # the last command differs from measured feedback
        bad = predictions[len(snapshots) - 1]
        if isinstance(bad, np.ndarray):
            actions[:, 5] = bad
        elif bad is not None:
            actions[-1, 5] = bad
        return actions

    monkeypatch.setattr(controller, "in_daemon_thread", infer)
    cfg = replace(controller.VLAConfig.load(), steps_per_chunk=1, min_playable_steps=1)
    vla = controller.VLAController(cfg)
    vla._molmo = SimpleNamespace(chunk=None, artifact_identity=BASE_ARTIFACT)
    robot = SimpleNamespace(arm="arm", units=Units.load(), observe=observe, station=station,
                            check=AsyncMock(return_value=problems or []), require_ready=Robot.require_ready)
    result = asyncio.run(vla.attempt(Session(robot, lease, log), "test", 3))
    chunks = [row for (path, row), _ in log.append.call_args_list if path == "vla.jsonl"]
    return result, snapshots, chunks, lease.log


def test_bad_tail_never_streams_and_exhausts_fresh_replans(monkeypatch):
    result, snapshots, chunks, sends = run_predictions(monkeypatch, [-0.22] * 4)
    assert result.stopped_by == "refused" and not sends
    assert len(snapshots) == len(chunks) == 4
    for row in chunks:
        assert row["played"] is None and "step 30 gripper.pos" in row["rejected"]
        assert np.isclose(row["rejected_actions"][-1][5], -0.22)


@requires_station
def test_green_wrist_prevents_inference_and_stops_an_open_stream(monkeypatch):
    result, _, chunks, sends = run_predictions(monkeypatch, [], green_at=1)
    assert result.stopped_by == "refused" and "solid-green" in result.report
    assert not chunks and not sends
    result, _, chunks, sends = run_predictions(monkeypatch, [None], green_at=2)
    assert result.stopped_by == "fault" and "solid-green" in result.report
    assert len(chunks) == 1 and result.details["streamed_steps"] == 1
    assert [kind for kind, *_ in sends if kind != "goal"] == ["open", "stop"]


def test_refused_green_wrist_waits_for_confirmed_recovery_before_judging():
    import time
    from unittest.mock import AsyncMock, Mock
    from autotune.judging.verifier import Verdict
    from autotune.loop.attempt import attempt
    from autotune.policies.vla.controller import VLAController
    from autotune.robot.robot import Observation, Session

    state = SimpleNamespace(mode="holding", fault=None, active_command=None, active_trip=None, interlocks=[])
    arm = SimpleNamespace(state=AsyncMock(return_value=state))
    station = SimpleNamespace(arm=lambda name: arm, lease_lost=asyncio.Event())
    green = np.full((24, 24, 3), (1, 135, 0), np.uint8)
    good = green.copy()
    good[:10] = 160
    frames = iter([good, green, good, green, good, good])

    async def observe():
        now = time.time_ns()
        return Observation(now, np.zeros(5), .5, {"stand": good, "wrist": next(frames)},
                           {"stand": now, "wrist": now})

    robot = SimpleNamespace(arm="arm", station=station, observe=AsyncMock(side_effect=observe),
                            check=AsyncMock(return_value=[]))
    session = Session(robot, FakeLease(), Mock())
    vla = VLAController()
    vla._molmo = Mock()
    judge = Mock(return_value=Verdict(False))
    result = asyncio.run(attempt(session, vla, "test", 3, judge=judge))
    assert result.stopped_by == "refused" and not session.lease.log
    assert robot.observe.await_count == 6 and not session.wrist_recovery_pending
    vla._molmo.chunk.assert_not_called()
    judge.assert_called_once()
    assert judge.call_args.args[1].images["wrist"] is good


@requires_station
def test_base_close_reaches_stream_only_after_mapping_and_rate_limit(monkeypatch):
    from autotune.robot.units import Units

    monkeypatch.setenv("VLA_DEPLOYMENT", "lefinal-so101")
    close = np.full(30, -0.22)
    result, _, chunks, sends = run_predictions(monkeypatch, [close] + [-0.22] * 4)
    assert result.details["streamed_steps"] == 1
    assert [e[0] for e in sends if e[0] != "goal"] == ["open", "stop"]
    first = chunks[0]
    assert first["rejected"] is None and first["close_steps_adjusted"] == 30
    assert np.allclose(first["raw_gripper_pct"], close)
    assert first["close_floor_pct"] == Units.load().action_limits()[0, 5]
    assert np.isclose(first["played"][0][5], first["state"][5] - 8, atol=0.01)
    assert all(c["rejected"] for c in chunks[1:])


@requires_station
def test_rejection_ends_stream_and_reanchors_to_feedback(monkeypatch):
    result, snapshots, chunks, sends = run_predictions(monkeypatch, [None, -0.19, None] + [-0.19] * 4)
    assert result.stopped_by == "refused" and result.details["streamed_steps"] == 2
    assert len(chunks) == 7 and snapshots[2][-1] == "stop"
    assert [kind for kind, *_ in sends if kind != "goal"] == ["open", "stop", "open", "stop"]
    assert chunks[0]["played"] == chunks[2]["played"]


def test_rejection_with_an_active_trip_is_a_fault(monkeypatch):
    result, snapshots, _, sends = run_predictions(monkeypatch, [-0.22], problems=["active trip: 6"])
    assert result.stopped_by == "fault" and "active trip" in result.report
    assert len(snapshots) == 1 and not sends


@requires_station
def test_only_wrist_interlock_before_stream_admission_can_hand_off(monkeypatch):
    from unittest.mock import AsyncMock
    from hebbian_rua.client.contract.station_api import CommandRefused

    refused = CommandRefused(reason="interlocked", detail="camera unavailable")
    send = AsyncMock(return_value=refused)
    monkeypatch.setattr(FakeLease, "send", send)
    lock = SimpleNamespace(kind="required_camera_unavailable", camera="wrist")
    state = SimpleNamespace(mode="holding", fault=None, active_command=None, active_trip=None, interlocks=[lock])
    arm = SimpleNamespace(state=AsyncMock(return_value=state))
    station = SimpleNamespace(arm=lambda name: arm, lease_lost=asyncio.Event())
    for camera, expected in [("wrist", "refused"), ("stand", "fault")]:
        lock.camera = camera
        result, _, _, sends = run_predictions(monkeypatch, [None], station=station)
        assert result.stopped_by == expected and not sends
        assert result.details["streamed_steps"] == 0
        send.assert_awaited_once()
        send.reset_mock()


def test_stale_wrist_image_never_reaches_inference():
    import time
    from unittest.mock import AsyncMock, Mock
    from autotune.policies.vla.controller import VLAController
    from autotune.robot.robot import Observation, Session

    vla = VLAController()
    vla._molmo = Mock()
    stale = Observation(time.time_ns(), np.zeros(5), .5, {}, {"wrist": time.time_ns() - 1_000_000_000})
    robot = SimpleNamespace(arm="arm", observe=AsyncMock(return_value=stale))
    lease = FakeLease()
    result = asyncio.run(vla.attempt(Session(robot, lease, Mock()), "test", 3))
    assert result.stopped_by == "refused" and not lease.log
    vla._molmo.chunk.assert_not_called()
