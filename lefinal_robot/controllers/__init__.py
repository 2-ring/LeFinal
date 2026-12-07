"""Controllers: bounded attempts at a goal, inside a recorded session.

    result = await controller.attempt(session, goal, max_seconds=30)

AstraController writes code through RUA's tools; VLAController streams MolmoAct2 action
chunks through RUA's stream_joints. Controllers act and report; they do not judge success.
`attempt_and_verify` wraps any attempt with before/after observations, the verifier and an
`attempts.jsonl` record (controller, goal, time span, verdict), so data.label/export can tell
VLA attempts from Astra demonstrations. `run_with_fallback` is the simplest policy on top
(try controllers in order until one is verified successful); the improvement loop builds on
attempt_and_verify directly.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Protocol

from lefinal_robot.robot import Session
from lefinal_robot.verifier import Verdict, verify


@dataclass
class AttemptResult:
    controller: str
    goal: str
    started_ns: int
    finished_ns: int
    report: str                      # the controller's own account (Astra's finish text, VLA stop reason)
    stopped_by: str                  # "finished", "time_limit", "fault", "refused", "error"
    details: dict = field(default_factory=dict)
    verdict: Verdict | None = None   # filled by attempt_and_verify

    @property
    def success(self) -> bool:
        return bool(self.verdict and self.verdict.success)


class Controller(Protocol):
    name: str

    async def attempt(self, session: Session, goal: str, max_seconds: float | None = None) -> AttemptResult: ...


async def attempt_and_verify(session: Session, controller: Controller, goal: str,
                             max_seconds: float | None = None, task: str | None = None) -> AttemptResult:
    before = await session.robot.observe()
    result = await controller.attempt(session, goal, max_seconds)
    await asyncio.sleep(0.3)  # let the scene settle before the "after" view
    after = await session.robot.observe()
    result.verdict = await asyncio.to_thread(verify, goal, before.images, after.images,
                                             robot_result=result.report, task=task)
    session.log.append("attempts.jsonl", {**asdict(result), "verdict": result.verdict.to_dict()})
    return result


async def run_with_fallback(session: Session, goal: str, controllers: Sequence[Controller],
                            max_seconds: float | None = None) -> list[AttemptResult]:
    """Try each controller until one is verified successful."""
    results = []
    for controller in controllers:
        result = await attempt_and_verify(session, controller, goal, max_seconds)
        results.append(result)
        print(f"[{controller.name}] {'success' if result.success else 'not verified'} "
              f"({result.stopped_by}): {result.verdict.evidence or result.report}", flush=True)
        if result.success:
            break
    session.outcome["attempts"] = [{"controller": r.controller, "success": r.success, "stopped_by": r.stopped_by}
                                   for r in results]
    return results
