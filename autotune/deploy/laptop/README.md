# deploy/laptop

Entry points run on the laptop next to the robot: `station.sh` (RUA station start/stop/status),
`python -m autotune.deploy.laptop.run_robot` (one goal with astra, vla, or vla,astra), `python -m autotune.deploy.laptop.process_run` (clean + label,
preview, export to data/autotune/shards/). All use the repo's `.venv`.

Both `run_robot` and `run_cycle` attempt a slow park on exit, including controller failures
and exceptions. If a required camera is the only interlock on an idle arm, parking waits
up to 25 seconds for it to clear. Keep the workspace clear during that wait. The arm can
return to rest automatically once the camera recovers. The routine checks the measured
rest pose before releasing torque and records the result in `parking.json`.
If parking fails, check the arm immediately. Torque may still be on. Pending withdrawal
after a release, `--dry-run`, and `--no-park` suppress automatic parking.

RUA writes controller samples while enabled. Before task motion, the runner checks for
fresh records in the station's trace directory (`$RUA_WORK_DIR/traces/controller`,
default `/tmp/autotune-rua/traces/controller`). If this fails, check that the arm is
disabled and idle before restarting the station. A stalled trace blocks automatic export.

`station.sh` saves the difference between Unix and monotonic time at startup in
`traces/controller-clock.json`. If the laptop sleeps between runs, the recorder
adjusts the timestamp in the run's trace filename so the cleaner stays aligned
with video and arm feedback. Each run's `trace_clock.json` records the original
filename and adjustment. Restart an older idle station once to enable this.

Solid-green or undecodable wrist images count as a camera outage. Between attempts
and during Astra observations, the arm can hold for up to 30 seconds while the feed
recovers. Keep the workspace clear. Recovery requires two consecutive usable wrist
captures with advancing timestamps at most 250 ms apart, fresh views and arm feedback,
and a clear interlock. An active Molmo stream stops on a bad observation and never
replays the pending chunk. Astra records waits and recoveries in `camera_recovery.jsonl`
and its wait counts against the attempt budget. A lost lease, arm fault, or persistent
outage stops the attempt.

In `run_cycle`, a stale wrist timestamp during Molmo motion stops the stream
immediately. Keep clear because motion can resume. After the arm settles, the
runner allows up to two seconds for two fresh captures. It checks the stopped
stream ID, lease, interlocks and station revision before and after recovery.
Astra reassesses the scene and the runner checks the station again before
continuing. The interrupted window counts against the original budget. Any
next window starts from a new observation. A failed stop, unresolved outage
or inconclusive judgment ends the run. Check the arm because torque can stay on.

On Oscar, driven from here: `python -m autotune.deploy.laptop.train setup|sync|submit|status` (background fine-tuning, see learning/train) and `python -m autotune.deploy.laptop.serve start|stop` (serve the promoted checkpoint and relay it for the VLA controller, see learning/serve).
