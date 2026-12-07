"""One judged attempt: observe -> controller acts (bounded) -> observe -> verify -> record.

    result = await attempt(session, controller, "grasp the purple block", max_seconds=20)

The building block of the improvement loop. Works for any controller; the verdict and the
attempt's controller, goal, time span and stop reason go to the run's attempts.jsonl.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict

from autotune.judging.verifier import verify
from autotune.policies.controller import AttemptResult, Controller
from autotune.robot.robot import Session

SETTLE_S = 0.3  # let the scene settle before the "after" view


async def attempt(session: Session, controller: Controller, goal: str, max_seconds: float | None = None,
                  task: str | None = None) -> AttemptResult:
    robot = session.robot
    before = await robot.observe()
    result = await controller.attempt(session, goal, max_seconds)
    await asyncio.sleep(SETTLE_S)
    after = await robot.observe()
    result.verdict = await asyncio.to_thread(verify, goal, before.images, after.images,
                                             robot_result=result.report, task=task)
    session.log.append("attempts.jsonl", {**asdict(result), "verdict": result.verdict.to_dict()})
    return result
