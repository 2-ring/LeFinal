# robot/ — the body

Everything about the physical arm and its sensors behind the RUA station: bring-up (station/),
cameras and geometry (sensing/), recording (recording/), joint units (units.py) and the Robot class.

Runs on the laptop. Interface: `Robot.connect()` → `check()` · `observe()` · `session(task, controllers)` · `attempt(session, controller, goal, max_seconds)` · `park()`.

units.py lives here (not under policies/vla) because the body's joint conventions are shared by Robot.observe, sensing, the VLA and the data export.
