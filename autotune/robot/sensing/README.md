# robot/sensing/ — cameras and geometry

Stand-camera model (pixel → 3D on a plane), its calibration against the arm (red-tape marker), and SO-101 forward kinematics.

Runs on the laptop. Interface: `CameraModel.load().pixel_to_plane(u, v, z)`, `fk(joints_rad)`, `python -m autotune.robot.sensing.stand_calibration collect|fit|check`.

## Validate the stand camera with a leader

The live display needs a GUI-enabled OpenCV build with HighGUI in place of
the headless build used for offline tests.

Keep the stand camera and robot base fixed. Leave the small red strip on the fixed jaw.
Remove other red objects and clutter from the workspace. The color detector cannot
distinguish a red object from the strip when the strip is hidden. Keep people clear
of the follower and leave access to the power switch. Run with RUA already serving
the follower and stand camera. Do not start the legacy LeRobot follower teleop at
the same time.

From the project root, launch the staged fit in preview mode.

```bash
cal=data/autotune/calibration
candidate="$cal/candidates/20261215-184023"
.venv/bin/python -m autotune.robot.sensing.validate_stand live "$candidate" --teleop
```

Omit `--teleop` for observation only. The window shows the predicted marker as a
cyan cross and the detected center as a magenta circle. Their XY separation in cm
uses the marker height calculated from the **measured** follower pose. This measures
agreement with the robot's kinematics. It cannot independently verify table height,
joint calibration or arbitrary object heights.

* Click the window and tap **Space** once to enable following. The leader starts
  relative to the current follower pose. Move slowly. Jaw opening stays fixed.
  Tap **Space** again to stop and hold. Reposition the leader while paused and
  tap **Space** to anchor again. A large leader jump pauses the stream.
* Stop for about one second per pose. The overlay lists areas needing samples.
  Collect at least 18 distinct poses across left, center and right at both near
  and far distances. Vary the wrist angle and height. Avoid forcing a limit.
* **Q**, Esc or closing the window ends recording and stops following. An enabled
  follower can remain holding. **P** also requests an automatic return to rest
  and torque release, so check that the return path is clear first.
* Check the printed validation folder under `data/autotune/calibration/validation`.
  Review the annotated `pose-*.jpg` files, `workspace.png`, `validation.json`,
  and `samples.jsonl`. Raw frames, states and RUA commands remain separate from
  training runs. Do not promote a session with wrong marker detections.

The coverage check requires at least two samples in each of six regions (tool Y
split at ±8 cm and radial distance at 29 cm), two at each height (tool Z split
at 9 and 16 cm), and at least 20 degrees of tilt variation. It is a minimum
sampling check. The limits for XY errors are median <1 cm, p90 <2 cm, maximum
<3 cm and length of the mean XY error vector <0.5 cm. The live fit stays frozen.
If it fails, inspect residuals and collect more fit points where needed, then
validate on fresh poses.

### Fit, replay and install

To reproduce the improved lens model, use two reviewed sweeps with the same
1280×720 optics and fixed-jaw marker. The first sweep defines the current camera
pose. The second constrains the shared lens and marker offset with its own camera
pose. Each folder supplies reviewed `points.csv` and a seed `candidate.json`.
Keep all validation recordings out of both fit sets. Use a new output directory.
The legacy `stand_calibration collect` and `fit` commands overwrite the active model.

```bash
.venv/bin/python -m autotune.robot.sensing.validate_stand fit \
  "$cal/review/20261215-184023" "$cal/review/20261214-144829" "$cal/candidates/refit"
```

Re-evaluate raw frames and timestamps offline with `validate_stand replay CANDIDATE RECORDING`.
Replay is diagnostic only. Activate a reviewed passing live session by supplying its
validation folder to the command below. It checks the session and candidate identity,
backs up the current model to `before.json`, then replaces the active JSON atomically.
Reload the model by starting a new robot client.

```bash
.venv/bin/python -m autotune.robot.sensing.validate_stand activate "$cal/validation/SESSION"
```
