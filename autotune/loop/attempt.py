"""One judged attempt: observe -> controller acts (bounded) -> observe -> judge -> record.

    result = await attempt(session, controller, "grasp the purple block", max_seconds=20)

The building block of the improvement loop. Works for any controller. The judge defaults to the
VLM verifier; the sub-goal cycle passes one that adds geometric evidence. The result,
verdict and any tags (e.g. {"phase": "vla_attempt", "cycle": 3}) go to the run's attempts.jsonl.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from dataclasses import asdict

from autotune.judging.verifier import Verdict, verify
from autotune.policies.controller import AttemptResult, Controller
from autotune.robot.robot import Observation, RobotNotReady, Session

SETTLE_S = 0.3  # let the scene settle before the "after" view

Judge = Callable[[Observation, Observation, AttemptResult], Verdict]


async def attempt(session: Session, controller: Controller, goal: str, max_seconds: float | None = None,
                  task: str | None = None, *, judge: Judge | None = None, tags: dict | None = None) -> AttemptResult:
    if session.outcome.get("withdrawal_pending"):
        raise RobotNotReady("Cannot start another attempt before release clearance is confirmed")
    robot = session.robot
    before = await robot.observe()
    result = await controller.attempt(session, goal, max_seconds)
    if session.outcome.get("withdrawal_pending"):
        # A positive placement verdict cannot authorize another controller or reset.
        result.stopped_by = "fault"
        result.report += " Clearance after release is unconfirmed."
    await asyncio.sleep(SETTLE_S)
    after = await robot.observe()
    if judge is None:
        result.verdict = await asyncio.to_thread(verify, goal, before.images, after.images,
                                                 robot_result=result.report, task=task)
    else:
        verdict = judge(before, after, result)
        result.verdict = await verdict if inspect.isawaitable(verdict) else verdict
    if result.stopped_by == "refused":
        # A trip during verification must prevent fallback to another controller.
        try:
            problems = await robot.check()
        except Exception as error:
            problems = [f"station check failed: {error}"]
        if problems:
            result.stopped_by = "fault"
            result.report += "; " + "; ".join(problems)
    session.log.append("attempts.jsonl", {**(tags or {}), **asdict(result), "verdict": result.verdict.to_dict()})
    return result
