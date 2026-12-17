# learning/data/ — runs to training data

## Full-video selection for hybrid demonstrations

The laptop cleans the recording at 30 Hz and labels motion under the recorded
subgoal. By default, `run_cycle` then calls `publish_video`. [Astra reviews both
cameras](../../judging/README.md) and picks the exact inclusive tick ranges for
each episode, even if the live check failed. The exporter preserves these cuts,
the original prompts, and the corresponding camera, state and command samples.
The older `training_eligible` labels do not filter these selections.

Each nonempty cycle produces a MolmoAct2 LeRobot dataset in
`data/autotune/shards/<run>-cycleNNN/`. The training sync uses its `manifest.json`.
Look for `selection: astra_video`, the review filename, evidence, source tick
ranges and episode offsets. The `success` field records whether Astra saw the
robot complete the subgoal. A useful partial demonstration can have `success: false`.
During live processing, each reviewed cycle publishes independently. A failed
review or export leaves that cycle untouched and the other cycles continue.
Check `review.json` for failures and the command's final error for published shards.
Missing context views are marked unavailable. Training ticks still require both
cameras within 200 ms. There is no automatic fallback to sequence labels.

To publish exactly the previews already reviewed for a cleaned run, use

```sh
.venv/bin/python -m autotune.learning.data.video_export "$RUN" --cached-only
```

This checks the source images and prompts against the cache and verifies the saved
clip boundaries offline. Omit `--cached-only` to allow a new review. Add `--replace`
to archive conflicting cycle shards under `data/autotune/archive/` before replacement.
Use `process_run RUN --export NAME` for a custom combined dataset. Avoid exporting
a second copy of clips already active in the collection. On hybrid recordings
`--no-verify` allows only cached reviews when exporting. `--only-success` restricts
video selections to completed subgoals. Legacy recordings, explicit mixed-controller
exports and `--no-video-review` use sequence labels.

## Legacy per-sequence selection

The live subgoal check must pass and the demonstration must be complete. Keep the
final continuous sequence, including approaches that lead directly to completion.
An excluded action or a failed continuity check splits the recording. To keep an
earlier episode, its last sequence must pass its intent review and show a new secure
grasp, a lift, or controlled movement toward the destination. The reviewer records
the change and before/after evidence in `object_progress`. A lift and carry can
therefore train separately from a release if the intervening descent stopped short.
An empty approach and retreat cannot qualify on their own.
Missing or mismatched reviews and a lost subgoal reset progress. Exclude cleanup after
completion and calls with no recorded motion.

Reviewers judge observable actions and constraints. An instruction to inspect alignment
adds no physical requirement. Actually aligning the jaws does. The exporter preserves
the original sequence verdict and records a separate `selection_reason` for exceptions.

* A completed motion can qualify when all physical requirements passed and only a
  mental inspection was uncertain.
* A partially aligned approach or a motion with unresolved checks needs observed
  progress, completed execution, two adjacent retained motions, continuous feedback
  on both sides and subsequent verified completion. Failed contact, clearance or
  other physical constraints exclude the motion. A single-action approach can rely
  on the live check of its own final pose when only positioning is disputed.
* A solver adjustment of at most 1 mm and 1 degree can qualify for a single pose
  step if every command finished. These limits apply to the solver's planned pose.
* After a successful demonstration, walk backward from each verified grasp, lift,
  transport or completed subgoal. Retain consecutive single-pose approaches that
  led directly to that outcome. The review must identify an approach, rule out
  harmful contact and unintended displacement, and give evidence. The minor shift
  exception below applies only to a fully successful approach. Only positioning
  can be disputed. A retreat, failed grasp, physical failure or missing evidence
  ends the walk. A completed approach in this chain may have a solver adjustment
  up to 2 mm and 1 degree. A path limit or execution stop cannot use this exception.
  The exporter requires continuous feedback through the end of the confirming
  segment. Its index is recorded in `confirmed_by` alongside the original verdict
  and the reason `approach confirmed by outcome`.
* A slight shift of the target alone may qualify if the approach review records
  `unintended_displacement: true`, `minor_target_shift: true`,
  `still_graspable: true` and `harmful_contact: false` with visual evidence.
  Every intent check must pass and the very next action must show a new secure
  grasp (`object_progress.kind` equals `grasped`). A later lift alone cannot
  confirm this exception. The exporter requires continuous feedback through
  the grasp. The selection reason is `minor shift confirmed by grasp`.
* A closing gripper may cause the target to settle between the fingers.
  For a displaced grasp, require an explicit `closure_settling: true` assessment
  with evidence, a measured closure, and a verified lift in the next motion.
  Both motions must finish successfully with no harmful contact. Grip must stay
  stable through the lift. The original displacement flag remains in the review.
* For a carry followed by an unsuccessful release, a timestamp-matched
  `transport_cut: true` annotation on the last transport motion can preserve
  the verified portion. Use this only after reviewing the full clip for
  interference. Include evidence for the cut. The exporter checks that the
  object stayed gripped through the carry and the jaws opened afterwards.
  The placement prompt remains the recorded subgoal. The per-segment
  `subgoal_complete` flag remains false. Release and later assistance stay out.
* A single `move_to_pose` with `stopped_short` gets a separate review. The object
  must remain secure with no visible harmful contact or unintended displacement.
  Any disputed check must be confined to the intended release pose. The preceding
  action must pass, and the very next action must open the gripper in place and
  complete the subgoal. The exporter checks the measured opening, grip throughout
  the approach and continuity across all trimmed pauses. Missing evidence keeps
  the motion out. The original controller and intent verdicts remain available.

For older reviews, optional `trajectory_checks.json` in the run directory contains a
list of local annotations. Each identifies a `call_id`, the original review's `t_ns`
as `review_ns`, the exact `requirement`, its `kind` (`inspection` or `positioning`)
and supporting `evidence`. A new review invalidates the old annotation.
For `stopped_short`, the local annotation can supply the verifier's `stop_review`
fields directly, including `object_secure`, `harmful_contact` and
`unintended_displacement`. The eligibility checks still apply.
For older reviews without object evidence, a timestamp-matched annotation can
supply `object_progress` with `kind` (`grasped`, `lifted` or `moved_toward_target`)
and `evidence`. Missing or uncertain evidence excludes the earlier episode.
For older reviews without `approach_review`, a timestamp-matched annotation can
supply that object with `kind` (`approach`, `retreat` or `other`), `harmful_contact`,
`unintended_displacement` and `evidence`. The optional `positioning_requirements`
list identifies exact untyped alignment checks. It cannot reclassify a typed
physical constraint.
For a recorded displacement whose review predates both shift fields, a
timestamp-matched annotation may add `minor_target_shift`, `still_graspable`
and `evidence` at the top level. Existing field values, including uncertainty,
take precedence. The original displacement flag stays intact.
For older closure reviews missing `closure_settling`, the same annotation
format can supply the boolean and its evidence.
Use `process_run --no-verify` to reprocess from disk. The original sequence reviews
stay intact, including unresolved checks listed in `clean/review_queue.json`.

## Offline recovery when the controller trace is missing

Use `process_run RUN --no-verify --recover-state` on a finished recording only
after checking its camera and command logs. The default live path still
requires a controller trace. When the trace is absent, recovery uses the
measured and commanded joints recorded in `state.jsonl`. It checks timestamps,
arm identity, faults, finite samples and gaps, then interpolates onto the 30 Hz
timeline. No replacement controller trace is written. The cleaner report and
export manifest record the sample rate and largest gap under `joint_recovery`.
Interpolation cannot recover movement between samples. Inspect the selected
motions before adding them to the collection.

## Joining successful Astra sequences

The cleaner saves the native joint and gripper readings in `clean/feedback.npz`, including
periods that disappear from the motion timeline. The exporter only joins adjacent eligible
sequences from the same subgoal and cycle. It checks the full interval between the last
retained frame and the next one, including motion that returns to the starting pose.

The [limits](continuity.py) allow up to 2° of movement per joint and 5% of full gripper
opening. The usual maximum gap between samples is 250 ms. During a stationary hold,
one gripper interval can exceed 250 ms up to a maximum of 350 ms if both readings
fall within the hold and show identical openings. The boundary records this interval
as `gripper_gap_s`. Joint sampling and grip checks during moving approaches retain
the 250 ms limit. These checks measure robot state and cannot detect object slip.

The exporter keeps the observation and command pairs in order. LeRobot numbers the frames
continuously at 30 Hz without inserting transition frames. In `manifest.json`, segments
with the same `episode` share a demonstration. `frame_start` gives each segment's offset
and legacy `boundary` entries record the measured changes or the reason for a split.
