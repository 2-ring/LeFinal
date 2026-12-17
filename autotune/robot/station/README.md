# robot/station/ — RUA bring-up

RUA station profile (so101.toml), start/stop script, servo gain setter, wrist-camera frame-interval fix, safe park.

Runs on the laptop. Use `bash autotune/deploy/laptop/station.sh start|stop|status`, `python -m autotune.robot.station.set_gains` (after LeRobot scripts), `python -m autotune.robot.station.park`.

Gotchas are listed in the [hardware guide](../../../docs/hardware.md#rua-station-astra-and-vla-control).

### Intermittent wrist camera on macOS

With the station running and arm disabled, monitor actual wrist JPEGs for one minute from the project root.

```sh
.venv/bin/python -m autotune.robot.station.check_wrist_fps http://127.0.0.1:8792 15 --seconds 60
```

The check reads the existing stream without taking a lease. It fails on invalid or solid-green frames, stale timestamps, capture gaps over 250 ms, or an unexpected frame rate. A pass while stationary only covers that cable position.

If gently lifting the slack in the wrist cable reproduces a gap, check the Mac USB log for matching errors.

```sh
/usr/bin/log show --last 2m --style compact --predicate 'process == "kernel" AND eventMessage CONTAINS "icspring camera@" AND eventMessage CONTAINS "transaction error"'
ioreg -p IOUSB -w0
```

Match the USB location to the wrist camera before replacing hardware. Check both plugs and leave slack for wrist rotation. If errors follow cable movement, replace the cable or the camera assembly if the lead is fixed. Changing USB ports may require updating MACOS_CAMERA_IDS in config.env.
