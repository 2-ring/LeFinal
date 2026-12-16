import asyncio

import numpy as np

from autotune.policies.vla.stream import JointStream


class FakeLease:
    def __init__(self, fail_after=None):
        self.log, self.fail_after = [], fail_after

    async def send(self, arm, command, operation_id):
        await asyncio.sleep(0.002)
        self.log.append(("open", 0, command.joints[0]))
        return object()

    async def update_stream_goal(self, operation, seq, joints, gripper_opening=None):
        await asyncio.sleep(0.004)
        if self.fail_after is not None and len(self.log) >= self.fail_after:
            raise ConnectionError("relay dropped")
        self.log.append(("goal", seq, joints[0]))
        return object()

    async def stop_arm(self, arm):
        self.log.append(("stop", None, None))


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


def run_predictions(monkeypatch, predictions, *, problems=None):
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
        return Observation(time.time_ns(), np.zeros(5), 0.5, {"stand": frame, "wrist": frame})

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
    robot = SimpleNamespace(arm="arm", units=Units.load(), observe=observe,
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
