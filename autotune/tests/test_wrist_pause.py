"""Exercise the hybrid wrist recovery path without a station, model or hardware."""
import asyncio
import json
import time
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from autotune.tests.station_sdk import requires_station
from autotune.judging.verifier import Verdict
from autotune.loop import config
from autotune.loop.cycle import run_cycle
from autotune.policies.vla import controller
from autotune.robot.recording.runlog import RunLog
from autotune.robot.robot import Session
from autotune.robot.units import Units
from autotune.tests.test_cycle_dry import FakeRobot, NoMotion, fake_ask
from autotune.tests.test_stream import FakeLease


@pytest.mark.parametrize("case", ["replan", "complete", "trip", "wrong_stream", "lost_lease", "stop_failed",
                                  "stuck", "changed_during_judge", "inconclusive", "interlock", "bad_feed"])
@requires_station
def test_stale_midstream_recovery(case, tmp_path, monkeypatch):
    attempts = import_module("autotune.loop.attempt")
    monkeypatch.setattr(attempts, "SETTLE_S", 0)
    if case == "stuck":
        monkeypatch.setattr(attempts, "WRIST_RECHECK_S", .08)
    state = SimpleNamespace(mode="holding", fault=None, active_command=None, active_trip=None, interlocks=[],
                            recovery_issue=None, revision=3, last_command=None)
    arm = SimpleNamespace(state=AsyncMock(return_value=state))
    robot = FakeRobot((.3, -.05, .2))
    robot.units = Units.load()
    robot.arm = "arm"
    robot.station = SimpleNamespace(arm=lambda name: arm, lease_lost=asyncio.Event())
    log = RunLog("test", ["vla", "astra"], ["stand", "wrist"], root=tmp_path)
    frames, predictions, judgments = [], [], []

    class Lease(FakeLease):
        async def stop_arm(self, arm):
            await super().stop_arm(arm)
            if case == "stop_failed":
                raise ConnectionError("stop not confirmed")
            if case == "lost_lease":
                robot.station.lease_lost.set()
            if case == "trip":
                state.active_trip = "effort"
            if case == "interlock":
                state.interlocks = [SimpleNamespace(kind="recovery_approval_required")]
            state.last_command = SimpleNamespace(
                command_id="other" if case == "wrong_stream" else str(self.operation),
                command=SimpleNamespace(kind="joint_stream"),
                phase=SimpleNamespace(completion=SimpleNamespace(outcome="stopped")))

        async def send(self, arm, command, operation_id):
            self.operation = operation_id
            return await super().send(arm, command, operation_id)

    session = Session(robot, Lease(), log)
    original = robot.observe

    async def observe():
        view = await original()
        view.joints = np.zeros(5)  # keep simulated predictions inside the SO-101 limits
        wrist = view.t_ns
        if session.lease.log:
            if session.lease.log[-1][0] != "stop":
                wrist -= 306_000_000
            else:
                if case == "stuck":
                    wrist -= 528_000_000
                frames.append(wrist)
                view.gripper = .4
        view.image_t_ns["wrist"] = wrist
        return view

    robot.observe = observe
    if case == "bad_feed":
        robot.check = AsyncMock(return_value=["solid-green wrist image"])

    async def predict(fn, features, *args, **kwargs):
        predictions.append(features["observation.state"].copy())
        if len(predictions) > 1:
            # End the second window without another physical command.
            await asyncio.sleep(.31)
        return np.tile(features["observation.state"], (30, 1))

    def judge(*args, **kwargs):
        assert len(set(frames)) >= 2
        assert session.lease.log[-1][0] == "stop"
        judgments.append(time.time_ns())
        if case == "changed_during_judge":
            state.revision += 1
        if case == "inconclusive":
            return Verdict(None, error="missing judgment")
        return Verdict(case == "complete" or len(judgments) > 1, "checked")

    monkeypatch.setattr(controller, "in_daemon_thread", predict)
    vla = controller.VLAController(replace(controller.VLAConfig.load(), steps_per_chunk=1, min_playable_steps=1))
    vla._molmo = SimpleNamespace(chunk=None)
    cfg = replace(config.load(), vla_check_seconds=.3, vla_max_seconds=.6)
    result = asyncio.run(run_cycle(session, "test", vla=vla, astra=NoMotion(), reset_controller=NoMotion(),
                                   cfg=cfg, ask=fake_ask, vlm_verify=judge))
    rows = [r for r in map(json.loads, (log.dir / "attempts.jsonl").read_text().splitlines())
            if r.get("phase") == "vla_attempt"]
    assert [e[0] for e in session.lease.log if e[0] != "goal"] == ["open", "stop"]
    assert "stale wrist image" in rows[0]["report"]
    assert sum(r["window_s"] for r in rows) <= cfg.vla_max_seconds
    if case in ("replan", "complete"):
        assert rows[0]["stopped_by"] == "wrist_recovered"
        assert result["outcome"] == "vla_succeeded"
        assert len(predictions) == len(judgments) == (2 if case == "replan" else 1)
        if case == "replan":
            assert predictions[1][5] != predictions[0][5]
    else:
        assert len(predictions) == 1
        assert result["outcome"] == "controller_fault"
        assert rows[0]["stopped_by"] == "fault"
