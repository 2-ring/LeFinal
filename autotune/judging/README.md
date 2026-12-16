# judging/ — did it work?

verifier.py: verify(subgoal, before_images, after_images, robot_result) → Verdict(success, evidence, scene_effect, source), a vision-language judge (gpt-6.2-astra) with optional physical checks. geometry.py: measurable checks for vocabulary sub-goals ("above X", "grasp X", "lift X", "place X on/in Y", "place X at (x, y)") from located objects, the tool pose and commanded-vs-measured gripper; `combine` lets geometry decide where it is defined and the VLM elsewhere.

Runs on the laptop (the VLM calls OpenAI). Used live by loop.attempt / loop.cycle and offline by learning/data/label.

## Live control and training reviews

The hybrid loop waits for one subgoal verdict per Astra demonstration and records it
in `attempts.jsonl`. A separate call to the same model reviews each sequence for
training. Up to two reviews can run concurrently. Their verdicts stay out of the
controller conversation. They run even with `--no-process`, which skips label and export.

The reviewer matches the pre-motion declaration in `intents.jsonl` to its action in
`tools.jsonl`. It takes the last recorded views before the action and the first views
after 300 ms of settling. Both cameras must have frames within 200 ms of each boundary,
before the next motion. A missing view or API error leaves the sequence unrated.
`sequence_verdicts.jsonl` contains the call IDs, frame paths and training verdicts.
The exporter uses execution order even if the reviews finish out of order.

For a completed recording, `python -m autotune.deploy.laptop.process_run RUN` retries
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
