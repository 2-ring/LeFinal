"""Parking regressions for direct and hybrid runs. No physical station."""

import asyncio
from contextlib import asynccontextmanager
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from autotune.deploy.laptop import run_cycle, run_robot
from autotune.judging.verifier import Verdict
from autotune.loop import attempt, reset
from autotune.policies.controller import AttemptResult
from autotune.robot.robot import Robot, RobotNotReady, Session


def state(**kwargs):
    fields = dict(mode="holding", active_command=None, active_trip=None, interlocks=[], fault=None,
                  rest_pose=[.1] * 5, measured_joints=[.11] * 5, revision=42, last_command=None)
    return SimpleNamespace(**{**fields, **kwargs})


def station(start, end, *, completed=True, released=True):
    result = SimpleNamespace(completed=completed, outcome="completed" if completed else "tripped", detail="")
    mover = SimpleNamespace(move_to_joints=AsyncMock(return_value=result), rehome=AsyncMock(return_value=result))
    final = state(mode="disabled") if released else end
    arm = SimpleNamespace(state=AsyncMock(side_effect=[start, end, final]),
                          disable=AsyncMock(return_value=SimpleNamespace(completed=True)))

    @asynccontextmanager
    async def lease(label):
        yield SimpleNamespace(arm=lambda name: mover)

    robot = Robot(SimpleNamespace(arm=lambda name: arm, holding_lease=lease), "arm", [])
    return robot, mover, arm


@pytest.mark.parametrize("slow", [True, False])
def test_park_uses_saved_pose_and_verifies_release(slow):
    start = state(measured_joints=[.5] * 5)
    robot, mover, arm = station(start, state(revision=43))
    assert asyncio.run(robot.park(slow=slow))
    if slow:
        mover.move_to_joints.assert_awaited_once_with(start.rest_pose, max_joint_speed=.4,
                                                       max_joint_acceleration=.85, max_joint_jerk=5.,
                                                       expected_revision=42)
        mover.rehome.assert_not_called()
    else:
        mover.rehome.assert_awaited_once_with(expected_revision=42)
    arm.disable.assert_awaited_once_with(expected_revision=43)
    assert arm.state.await_count == 3


@pytest.mark.parametrize("problem", [
    {"active_trip": "effort"}, {"active_command": "moving"}, {"fault": "motor"}, {"interlocks": [1]},
    {"rest_pose": None}, {"rest_pose": [float("nan")] * 5}, {"mode": "disconnected"},
    {"last_command": SimpleNamespace(phase=SimpleNamespace(completion=SimpleNamespace(outcome="tripped")))},
])
def test_unsafe_start_does_not_attempt_return(problem):
    robot, mover, arm = station(state(**problem), state())
    assert not asyncio.run(robot.park(slow=True))
    mover.move_to_joints.assert_not_called()
    mover.rehome.assert_not_called()
    arm.disable.assert_not_called()


@pytest.mark.parametrize("end", [
    state(measured_joints=[.5] * 5), state(measured_joints=None), state(measured_joints=[float("nan")] * 5),
    state(active_trip="effort"), state(fault="motor"), state(mode="moving"),
])
def test_park_never_disables_after_uncertain_return(end):
    robot, mover, arm = station(state(), end)
    assert not asyncio.run(robot.park(slow=True))
    assert mover.move_to_joints.await_count == 1
    arm.disable.assert_not_called()


def test_trip_cannot_be_hidden_by_returning_to_holding_near_rest():
    robot, mover, arm = station(state(), state(), completed=False)
    assert not asyncio.run(robot.park(slow=True))
    assert mover.move_to_joints.await_count == 1
    arm.disable.assert_not_called()


def test_successful_disable_response_requires_station_confirmation():
    robot, _, _ = station(state(), state(), released=False)
    assert not asyncio.run(robot.park(slow=True))


@pytest.mark.parametrize("pending, error", [(False, None), (False, ConnectionError("station")), (True, None)])
def test_cli_reports_unconfirmed_parking_even_after_success(monkeypatch, capsys, tmp_path, pending, error):
    log = SimpleNamespace(dir=tmp_path, write=Mock())

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield SimpleNamespace(log=log, outcome={"withdrawal_pending": pending})

    park = AsyncMock(return_value=False, side_effect=error)

    @asynccontextmanager
    async def connect():
        yield SimpleNamespace(check=AsyncMock(return_value=[]), session=session, park=park)

    result = SimpleNamespace(controller="astra", success=True, stopped_by="finished",
                             verdict=SimpleNamespace(evidence="on plate"))
    monkeypatch.setattr(Robot, "connect", connect)
    monkeypatch.setattr(run_robot, "attempt", AsyncMock(return_value=result))
    args = SimpleNamespace(controller="astra", max_seconds=10, dry_run=False, no_park=False,
                           goal="place", no_label=False)
    assert asyncio.run(run_robot.main(args)) == 1
    output = capsys.readouterr().out
    if pending:
        park.assert_not_called()
        assert "Automatic parking withheld" in output
    else:
        park.assert_awaited_once_with(slow=True)
    assert "Torque may still be on" in output
    name, record = log.write.call_args.args
    assert name == "parking.json" and record["disabled"] is False
    assert not (tmp_path / "parked-stand.jpg").exists()


@pytest.mark.parametrize("case", ["pending", "pending_no_park", "interrupted", "failed", "exception",
                                  "cleared", "dry_run", "no_park"])
def test_hybrid_parking_and_handoff(monkeypatch, capsys, tmp_path, case):
    log = SimpleNamespace(dir=tmp_path, write=Mock())
    state = {}
    park = AsyncMock(return_value=case == "cleared",
                     side_effect=ConnectionError("station") if case == "exception" else None)

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield Session(None, None, log, state)

    @asynccontextmanager
    async def connect():
        yield SimpleNamespace(check=AsyncMock(return_value=[]), session=session, park=park)

    async def cycle(session, task, *, cycle, **kwargs):
        if cycle == 1 and case in ("pending", "pending_no_park", "interrupted", "cleared"):
            session.outcome["withdrawal_pending"] = True
            if case == "interrupted":
                raise ConnectionError("lost release reply")
            if case == "cleared":
                session.outcome.pop("withdrawal_pending")
            return dict(cycle=cycle, outcome="demo_succeeded")
        return dict(cycle=cycle, outcome="task_done")

    run = AsyncMock(side_effect=cycle)
    monkeypatch.setattr(Robot, "connect", connect)
    monkeypatch.setattr(run_cycle, "run_cycle", run)
    args = SimpleNamespace(task="place", dry_run=case == "dry_run", no_process=True, until_done=True,
                           max_cycles=2, no_park=case in ("no_park", "pending_no_park"), subgoal=None)
    if case == "interrupted":
        with pytest.raises(ConnectionError, match="lost release reply"):
            asyncio.run(run_cycle.main(args))
    else:
        expected = 0 if case in ("cleared", "dry_run", "no_park") else 1
        assert asyncio.run(run_cycle.main(args)) == expected
    assert run.await_count == (2 if case == "cleared" else 1)
    if case in ("failed", "exception", "cleared"):
        park.assert_awaited_once_with(slow=False)
    else:
        park.assert_not_called()
    if args.no_park or args.dry_run:
        log.write.assert_not_called()
    else:
        name, record = log.write.call_args.args
        assert name == "parking.json" and record["disabled"] is (case == "cleared")
        if case != "cleared":
            assert "Torque may still be on" in capsys.readouterr().out


def test_pending_release_blocks_reset_return_even_with_positive_verdict(monkeypatch):
    attempts = import_module("autotune.loop.attempt")
    monkeypatch.setattr(attempts, "SETTLE_S", 0)
    monkeypatch.setattr(attempts, "verify", lambda *a, **kw: Verdict(True, "placed"))
    robot = SimpleNamespace(observe=AsyncMock(return_value=SimpleNamespace(images={})))
    session = Session(robot, Mock(), Mock())

    async def release(session, goal, max_seconds):
        session.outcome["withdrawal_pending"] = True
        return AttemptResult("reset", goal, 1, 2, "released", "finished")

    controller = SimpleNamespace(attempt=AsyncMock(side_effect=release))
    plan = reset.ResetPlan(moves=[{"object": "tape", "to": [.1, .2]}] * 2)
    result = asyncio.run(reset.execute(session, plan, Mock(), controller, SimpleNamespace(reset_max_seconds=5),
                                       AsyncMock()))
    assert not result["restored"] and result["tasks"][0]["stopped_by"] == "fault"
    session.lease.arm.assert_not_called()
    with pytest.raises(RobotNotReady):
        asyncio.run(attempt(session, controller, "next"))
    assert controller.attempt.await_count == 1
