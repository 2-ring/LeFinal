# learning/data/ — runs to training data

clean (drop holds, resample to 30 Hz), label (sub-goal segments + verdicts, controller-tagged), export (LeRobot dataset in the MolmoAct2 format + train_norm.json), preview (episode video). After a successful correction, the hybrid loop schedules `save_demo` to run when its sequence reviews finish. The training sync picks up complete shards by manifest.

Runs on the laptop. Interface: `label(run)`, `export(runs, name, only_success, controllers=("astra",))` (writes manifest.json; resets never exported), or `python -m autotune.deploy.laptop.process_run`.

Output: <run>/clean/ and data/autotune/shards/<name>/.

## Selecting a continuous Astra demonstration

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
  harmful contact and unintended displacement, and give evidence. Only positioning
  can be disputed. A retreat, failed grasp, physical failure or missing evidence
  ends the walk. A completed approach in this chain may have a solver adjustment
  up to 2 mm and 1 degree. A path limit or execution stop cannot use this exception.
  The exporter requires continuous feedback through the end of the confirming
  segment. Its index is recorded in `confirmed_by` alongside the original verdict
  and the reason `approach confirmed by outcome`.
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
Use `process_run --no-verify` to reprocess from disk. The original sequence reviews
stay intact, including unresolved checks listed in `clean/review_queue.json`.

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
and `boundary` records the measured changes or the reason for a split.
