"""The VLA-first improvement loop (to be built).

Intended interface: `await run_subgoal(robot, session, goal) -> list[AttemptResult]` applying the
retry/takeover rule from config/loop.toml, and `run_task(...)` over Astra-proposed sub-goals.
"""
