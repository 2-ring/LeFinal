# policies/vlm/ — Astra

The laptop runs `AstraController(model, effort).attempt(session, goal, max_seconds)`.
It calls OpenAI's gpt-6.2-astra with the RUA tools in `agent.py` (vendored under
`licenses/RUA-LICENSE`). The local harness lives in `controller.py`, `prompts.py`
and [tools](tools/README.md).

Each direct `action_sequence` names one `subgoal`. The harness previews Cartesian
targets before dispatch. After motion it waits for the arm to hold and for both
cameras and arm feedback to update. The minimum delay after a test lift is
500 ms to let early slips become visible. Other moves use 100 ms. A fault,
trip or one-second timeout waiting for fresh feedback stops the attempt.

At approach, Astra can see a marked crop alongside the original wrist view.
Descent, closing and a test lift take separate turns. After a full close or
possible contact, Astra can reopen in place or try a short lift. Once the tool
has risen 10 mm, Astra sees the wrist frame from the close alongside the current
views. It must describe evidence of retention in both cameras before continuing
the carry. Immediately before each carry motion, the controller checks whether
the wrist view changed while Astra was deciding. A large change sends Astra
back to the cameras. Retention still depends on Astra's visual judgment.

After a low placement, Astra releases in place and lifts the open gripper
clear of the destination. This also applies when Astra takes over a placement
with an object already held. Both runners withhold automatic parking until the
release succeeds and fresh feedback confirms opening and clearance. If Astra
stops before clearance, the hybrid loop also blocks resets and handoffs.
Both runners record the parking result in `parking.json` when automatic parking
is enabled. Failed or withheld parking returns status 1. Check the station
immediately because torque may still be on.

For Astra-only trials, `final-stand.jpg` records the scene used for verification
before parking. The runner then requests a slow return to the station's rest
pose, checks the joint feedback and confirms that torque is disabled. See
`parking.json` for the result and `parked-stand.jpg` for the scene after a
confirmed return. Compare both images when reviewing a placement.

In the hybrid loop, Astra keeps one conversation for the assigned subgoal. Each
`action_sequence` requires an observable `intent` before motion. The controller records
the call ID, sequence number and timestamps, then submits the action for background
review. Astra uses fresh observations and its previous tool results to correct mistakes.
It calls `finish` when done. The loop independently verifies the final subgoal.

Run the offline regressions from the project root without a robot or API key.

```sh
python -m pytest -q autotune/tests/test_astra_harness.py autotune/tests/test_astra_parking.py
```
