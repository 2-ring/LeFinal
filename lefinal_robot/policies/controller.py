"""What every policy implements: a bounded attempt at a goal inside a recorded session.

    result = await controller.attempt(session, goal, max_seconds=30)

Controllers act and report; they do not judge success. Robot.attempt wraps any controller
with before/after observations, the verifier and an attempts.jsonl record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from lefinal_robot.judging.verifier import Verdict
    from lefinal_robot.robot.robot import Session


@dataclass
class AttemptResult:
    controller: str
    goal: str
    started_ns: int
    finished_ns: int
    report: str                      # the controller's own account (Astra's finish text, VLA stop reason)
    stopped_by: str                  # "finished", "time_limit", "fault", "refused", "error"
    details: dict = field(default_factory=dict)
    verdict: "Verdict | None" = None  # filled by Robot.attempt

    @property
    def success(self) -> bool:
        return bool(self.verdict and self.verdict.success)


class Controller(Protocol):
    name: str

    async def attempt(self, session: "Session", goal: str, max_seconds: float | None = None) -> AttemptResult: ...
