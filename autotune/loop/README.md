# Hybrid control loop

Run `python -m autotune.deploy.laptop.run_cycle "task" --until-done` on the laptop. Omit
`--until-done` for a single subgoal. A dry run exercises one Molmo window without motion.

1. Astra proposes a subgoal. The loop records the arm pose and locates the named objects.
2. Molmo gets up to five 3-second windows. The arm holds while Astra checks the camera
   views after each window. Connection and verification time fall outside the 15 seconds.
   A verified result advances to the next subgoal. A refusal can trigger an early handoff.
3. Astra takes over from the current scene by default. It keeps one conversation, including
   observations and action results, for up to 180 seconds or 60 model turns. It declares
   the expected visible change in `intent` before each sequence. The laptop records this in
   `intents.jsonl`. RUA enforces its own motion limits. An admitted motion can finish after
   the deadline. A controller fault stops the loop.
4. A [background verifier](../judging/README.md) reviews each sequence for training.
   Astra corrects its own actions using fresh views. When Astra calls `finish` or reaches
   its limit, the loop waits for a separate verdict on the whole subgoal. This verdict
   determines the cycle outcome. With `--until-done`, the planner can continue while
   training reviews are pending.
5. After a successful demo, the exporter waits for its background reviews and saves
   eligible actions through subgoal completion in `data/autotune/shards/<run>-cycleNNN/`.
   A single uncertain motion can qualify between verified actions when the robot
   completed each step, the reviewer saw progress and no requirement failed.
   When the robot stays steady,
   Molmo gets one 30 Hz episode with the thinking pauses removed. A change in robot
   state or a gap in feedback starts a separate episode. The [continuity checks](../learning/data/README.md)
   use the robot measurements throughout each pause. The manifest records each intent,
   both outcomes and the decision at each join. Cleanup after completion stays out of
   training. Missing frames for a selected sequence prevent publication. The raw logs
   remain available. Use `--no-process` to skip labeling and export.

[Loop settings](../config/loop.toml) control timing, reset policy and geometry. The limit
on consecutive failed cycles counts one failure per unsuccessful demonstration.
