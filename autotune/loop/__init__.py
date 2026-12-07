"""The VLA-first improvement loop.

Built: `attempt(session, controller, goal, max_seconds)` -> AttemptResult with a verdict (attempt.py).
To be built: `await run_subgoal(robot, session, goal) -> list[AttemptResult]` applying the
retry/takeover rule from config/loop.toml, and `run_task(...)` over Astra-proposed sub-goals.
"""

from autotune.loop.attempt import attempt

__all__ = ["attempt"]
