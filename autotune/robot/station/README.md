# robot/station/ — RUA bring-up

RUA station profile (so101.toml), start/stop script, servo gain setter, wrist-camera frame-interval fix, safe park.

Runs on the laptop. Use `bash autotune/deploy/laptop/station.sh start|stop|status`, `python -m autotune.robot.station.set_gains` (after LeRobot scripts), `python -m autotune.robot.station.park`.

Gotchas are listed in the top-level README (RUA station section).
