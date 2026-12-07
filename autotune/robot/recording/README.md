# robot/recording/ — what happened

SessionRecorder (every camera frame, robot state, RUA commands, on one Unix-ns clock) and RunLog (the run folder: model turns, actions with controller/sub-goal/time span, attempts, controller-trace slice).

Runs on the laptop, inside Robot.session. Output: data/autotune/runs/<time>-<task>/ (format in runlog.py).
