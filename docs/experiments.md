# MolmoAct2 experiment notes

## December 3, 2026 · Red tape pickup

Basic MolmoAct2 approached the roll with both playback lengths. Across six completed trials, **8 and 16 targets between camera updates each produced 0 lifts in 3 attempts**. Sixteen targets gave the closer approach in the first pair, but that advantage did not repeat consistently.

In the closest 16-target trial, the fingertips reached the near rim in the wrist view. In the closest 8-target trial, they aligned with the roll opening. In both, the commanded gripper opening barely changed near the tape. The clearest baseline finding is that Molmo could approach the tape with either setting, while a secure grasp remained the limiting step.

These preliminary trials are separate from the [six-task benchmark](../experiments/benchmark/README.md).

## Astra coaching at a human-flagged stall

Set `OPENAI_API_KEY` in the project’s local `config.env` using the API project
that holds the credits. An exported shell value takes precedence. Start the Oscar Molmo tunnel. Launch one condition per trial:

```bash
.venv/bin/python scripts/rollout_molmo.py --coach without-demo --gripper-feedback current
.venv/bin/python scripts/rollout_molmo.py --coach with-demo --gripper-feedback current --demo-video /path/to/pickup.mp4
```

For the demo condition, supply a 1920 × 1080 stand-camera pickup video with the pickup visible in the configured crop at frames 30, 92, 119, 134, 149, and 182 (zero-based).

Reset the arm, red object, and clear plastic bin to matched starting positions between trials. Type
`/start`, then `/stuck` when progress stalls. At the next chunk boundary the arm
holds position while Astra sees up to four stand/wrist pairs from the two seconds ending at the pause. The last pair shows the paused pose. The same window includes timestamped gripper commands and measured openings in percent. The
demo condition adds six stand-camera reference images of the pickup phase. Astra sees the original goal. Molmo receives Astra’s immediate movement
instruction labeled “Current subgoal” as its task on every recovery chunk, for up
to 12 chunks of 16 actions (6.4 seconds of commanded motion at 30 Hz), with a
30-second wall-clock limit starting after Astra replies. Score `/placed` once the robot releases the red object inside the clear plastic bin.
Score `/lift` for a lift only, or `/miss` if neither occurred. Use `/stop`
to abort. The trial folder under `data/live_red_object/` contains the
condition, submitted JPEGs, correction, API token usage, operator score (if
entered), and the existing Molmo request and joint traces.

## Reviewing a rollout

Every new Molmo rollout writes `stand.mp4` and `wrist.mp4` in its run folder.
Both videos sample the 224 × 224 policy camera feeds at 30 fps, including while
the arm holds for inference or Astra. Playback starts at rollout time zero.
`video_frames.csv` maps each zero-based frame index to playback seconds and the
host capture time of each camera image, in seconds relative to rollout start.
Repeated capture times indicate a held image. A blank capture time indicates
a black placeholder before the first sample. The two USB cameras capture independently.

`events.jsonl` gives each event's `time_s` and `video_frame` on that same clock.
Seek either video to `time_s`. The coached timeline records the accepted
`stuck` command, `astra_request_sent`, and `astra_reply_received` with the exact
subgoal. `molmo_first_subgoal_request` identifies the start of the first
successful corrected inference and includes its request ID and result time.
`first_subgoal_action_sent` marks the first recovery command sent to the arm.
These are host-side timestamps. Joint trace `time_s` uses the same origin.

## Molmo gripper feedback

Launch `.venv/bin/python scripts/rollout_molmo.py --coach without-demo --gripper-feedback current` for motor-current feedback
from the first Molmo request and Astra coaching on `/stuck`. Type `/start` to
begin. Each chunk includes the goal and up to four gripper readings, oldest first:
last sent opening, measured opening, and raw STS3215 Present_Current counts.
Opening percentages in the prompt are rounded to whole numbers. The CSV retains timestamps and full precision. The first target can be unknown. Samples use the rollout video clock and are
collected at least 150 ms apart. After Astra replies, each recovery request
uses Astra’s correction in place of the original goal. The client uses the deployment tokenizer to keep the full
sequence below 576 valid tokens. Older readings are dropped first. A long instruction
can fall back to just the newest current value; an instruction too long even for
that is rejected locally. The request log includes the full valid-token count. Inspect `gripper_feedback.csv` for sensor samples
and `camera_pairs/requests.jsonl` for the actual instructions.

For a Molmo-only comparison, use `--coach off --task "Pick up the red object and place it in the clear plastic bin."` in both trials. Select
`--gripper-feedback current` or `--gripper-feedback position`; both log current,
and the position condition omits it from the model input. In these trials
`/stuck` starts the same recovery budget. Use `--gripper-feedback off` to
disable sampling and omit the feedback text entirely.
