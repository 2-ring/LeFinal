# policies/vlm/tools/ — Astra's extra tools

`locate.locate(camera_model, stand_view, call)` uses the exact stand image and
arm sample saved by the controller. Supply `x_px`, `y_px` and the clicked
surface's `height_m` above the table. The red cross marks the target. The
model sees `position_mm`. Logged `x`, `y`, `z` and `raw_xyz_m` use metres.

When the fixed finger's red strip is visible, `fixed_jaw_px` gives its centre.
The cyan ring shows the matched strip. This adjusts pan and tilt for one lookup
with the camera centre and roll held fixed. A single mark cannot correct camera
translation or a wrong surface height. Use the estimate for a hover and check
the wrist image. If the gripper or tape moves on its mount, remeasure
`locate.MARKER_M` in the tool frame.

`wrist.guide` adds a separate `wrist_sweep` crop to a low, downward view with
the gripper open. The cyan ring marks the fixed red fingertip. The yellow
arrows trace the visible part of the white fingertip's unloaded closing path.
The white finger starts beyond the right edge when fully open. Look for
material across this path and check finger depth in the stand view. A target
can overlap the line while still being above or below the fingers.

The guide uses the current 640×480 wrist mount. It abstains if the marker is
missing or out of position. After moving the camera, check the path against
an empty close before reusing the guide. The arrows give no metric scale.

`sequence.py` checks the complete proposal before sending it to RUA. It rejects
pose projections off by more than 10 mm or 5 degrees. Those limits apply to
the solver's prediction. The arm can still stop short during execution. A
test lift requests 10–60 mm upward, at most 20 mm sideways and at most 30
degrees per second. The controller uses measured rise to decide when to
request `held_evidence.stand` and `held_evidence.wrist`.

Before carrying, `wrist.changed_fraction` compares the last view Astra saw to
a stationary wrist frame up to 250 ms old. It averages pixels over a 40×30
grid and removes global brightness shifts. If 5% or more of the cells change
by over 35 in any channel, the controller rejects the motion and requests a
fresh assessment. See `carry_checks.jsonl` for the scores and call IDs.
A falling object can trigger this check even when jaw feedback stays constant.

After a low release, `sequence.Withdrawal` accepts one rising goal at a time
within 20 mm of release XY, capped at 30 degrees per second. When available,
Astra sees a nearby hover pose measured during the carry. The measured tool
height must reach the tallest configured rim plus the hover margin, with a
120 mm minimum. These endpoint checks cannot detect obstacles along a path.
