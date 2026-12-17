# judging/ — did it work?

verifier.py: verify(subgoal, before_images, after_images, robot_result) → Verdict(success, evidence, scene_effect, source), a vision-language judge (gpt-6.2-astra) with optional physical checks. geometry.py: measurable checks for vocabulary sub-goals ("above X", "grasp X", "lift X", "place X on/in Y", "place X at (x, y)") from located objects, the tool pose and commanded-vs-measured gripper; `combine` lets geometry decide where it is defined and the VLM elsewhere.

Runs on the laptop (the VLM calls OpenAI). Used live by loop.attempt / loop.cycle and offline by learning/data/label.

## Live control and training reviews

The hybrid loop records separate subgoal and overall task verdicts in `attempts.jsonl`
from one call after each Molmo window or Astra demonstration. A verified overall
result can end the run even if the subgoal failed. The default [full-video review](#selecting-clips-from-the-whole-demonstration)
runs after the session and determines which frames enter the training collection.
It can retain useful progress from a failed attempt. Dry runs and `--no-process` skip
training review and export.

## Legacy per-sequence reviews

Use `--no-video-review` with `run_cycle` or `process_run` for the earlier approach.
During recording up to two sequence reviews can run concurrently. Their verdicts
stay out of the controller conversation.

The reviewer matches the pre-motion declaration in `intents.jsonl` to its action in
`tools.jsonl`. It takes the last recorded views before the action and the first views
after 300 ms of settling. Both cameras must have frames within 200 ms of each boundary,
before the next motion. A missing view or API error leaves the sequence unrated.
`sequence_verdicts.jsonl` contains the call IDs, frame paths and training verdicts.
The exporter uses execution order even if the reviews finish out of order.

For a completed recording, `python -m autotune.deploy.laptop.process_run RUN --no-video-review` retries
missing or errored reviews via the API. Use `--no-verify` to read existing verdicts only.
A missing or unsuccessful final subgoal check leaves the demonstration out of training.

## Checking a recorded Astra correction

The verifier checks every part of the intent declared before motion. A contradicted
requirement fails the chunk. Unverified requirements prevent a pass. A complete
intermediate intent can pass even when the subgoal needs more work.

To request a fresh API evaluation using the original camera frames, run

```sh
.venv/bin/python -m autotune.judging.rejudge "$RUN" "$OUT/verdicts.jsonl"
.venv/bin/python -m autotune.learning.data.astra_replay "$RUN" --verdicts "$OUT/verdicts.jsonl" --output "$OUT/recheck.mp4"
```

The first command sends the task, intent, robot report and stand and wrist images
to the configured OpenAI model for each chunk. It uses the last frames before
the attempt and the first frames after the settling interval. It omits geometry
and previous verdicts. The output file must be new. The second command runs
locally and shows both the original and new intent verdicts. Neither command
changes the recorded labels or exports training data.

## Selecting clips from the whole demonstration

For a completed, cleaned run, run the following command to preview what Astra
would keep. The standalone command only writes the review and previews.
The hybrid loop runs the same review by default and [publishes the selected
clips](../learning/data/README.md) after the recording ends.

```sh
.venv/bin/python -m autotune.judging.video_review "$RUN"
```

This sends paired stand and wrist images, recorded subgoals and action descriptions
to the configured OpenAI Astra model with `store=False`. It reviews one full Astra
demonstration per request, including unsuccessful attempts. It excludes Molmo
rollouts and resets. The request includes every selectable 30 Hz frame pair as
ordered, downscaled image grids. Repeated pairs share a tile with a range of tick
numbers. During pauses and after motion, non-selectable views sampled at 4 Hz
provide context, including possible human intervention. Short events between
these views can be missed. The reviewer sees no existing eligibility labels.

The recorded demonstration goal must match Molmo's recorded goal for the cycle,
the intent declaration, action and segment. Astra supplies only a verdict,
evidence and inclusive tick ranges. The validator rejects changes to the prompt,
overlap, out-of-order ranges and cuts across action boundaries. A clip can span
two actions only when the selected ends meet and the original feedback confirms
continuity. No frames are synthesized across a cut.

The default output is `data/autotune/previews/<timestamp>/astra-video/`.
`review.json` lists the recorded prompts, candidate blocks, accepted ranges,
source call IDs and clip filenames. `selections.mp4` plays the clips back to back.
Each clip preview shows the two original camera views and Astra's evidence outside
the images. Content hashes allow reuse of unchanged responses. The review never
changes the recorded prompts or the train/test split.
