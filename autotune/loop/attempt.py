"""One judged attempt: observe -> controller acts (bounded) -> observe -> judge -> record.

    result = await attempt(session, controller, "grasp the purple block", max_seconds=20)

The building block of the improvement loop. Works for any controller. The judge defaults to the
VLM verifier; the sub-goal cycle passes one that combines geometric checks with it. The result,
verdict and any tags (e.g. {"phase": "vla_attempt", "cycle": 3}) go to the run's attempts.jsonl.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from dataclasses import asdict

from autotune.judging.verifier import Verdict, verify
from autotune.policies.controller import AttemptResult, Controller
from autotune.robot.robot import Observation, Session

SETTLE_S = 0.3  # let the scene settle before the "after" view

Judge = Callable[[Observation, Observation, AttemptResult], Verdict]


async def attempt(session: Session, controller: Controller, goal: str, max_seconds: float | None = None,
                  task: str | None = None, *, judge: Judge | None = None, tags: dict | None = None) -> AttemptResult:
    robot = session.robot
    before = await robot.observe()
    result = await controller.attempt(session, goal, max_seconds)
    await asyncio.sleep(SETTLE_S)
    after = await robot.observe()
    if judge is None:
        result.verdict = await asyncio.to_thread(verify, goal, before.images, after.images,
                                                 robot_result=result.report, task=task)
    else:
        verdict = judge(before, after, result)
        result.verdict = await verdict if inspect.isawaitable(verdict) else verdict
    session.log.append("attempts.jsonl", {**(tags or {}), **asdict(result), "verdict": result.verdict.to_dict()})
    return result
