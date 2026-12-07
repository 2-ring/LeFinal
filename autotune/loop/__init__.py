"""The VLA-first improvement loop.

Built: `attempt(session, controller, goal, max_seconds, judge=..., tags=...)` (attempt.py) and one
sub-goal cycle `run_cycle(session, task, vla=, astra=, reset_controller=)` (cycle.py).
To be built: chaining cycles over a whole task and handing shards to background fine-tuning.
"""

from autotune.loop.attempt import attempt

__all__ = ["attempt"]
