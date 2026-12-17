# robot/recording/ — what happened

SessionRecorder (every camera frame, robot state, RUA commands, on one Unix-ns clock) and RunLog (the run folder: model turns, actions with controller/sub-goal/time span, attempts, controller-trace slice).

Runs on the laptop, inside Robot.session. Output: data/autotune/runs/<time>-<task>/ (format in runlog.py).

## Reading archived runs

Keep `frames.jxl.zip` and `frames.jxl.zip.sha256` together in each archived run.
The ZIP holds reversible JPEG XL files and a manifest of original paths, byte
counts, timestamps, inode numbers, modes and SHA-256 hashes. The original paths
in `frames.jsonl` still identify the frames. Replay, review and export read these
on demand with `djxl` (on macOS, `brew install jpeg-xl`). Existing training shards
are independent of this archive. New recordings still write ordinary JPEGs.

From the project root, set `RUN` to a single run directory and use

```sh
.venv/bin/python -m autotune.robot.recording.frames "$RUN"
.venv/bin/python -m autotune.robot.recording.frames "$RUN" --restore
```

The first command verifies the archive and every reconstructed JPEG. The second
also restores missing files for tools that expect loose JPEGs. It keeps the
archive and refuses to overwrite different images. Allow enough space for both
copies. For an individual extracted file, `djxl 123.jpg.jxl 123.jpg` reconstructs
the original JPEG. Verify it against the last field of its manifest entry.
