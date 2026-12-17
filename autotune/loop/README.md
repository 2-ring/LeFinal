# Hybrid control loop

Run `python -m autotune.deploy.laptop.run_cycle "task" --until-done` on the laptop. Omit
`--until-done` for a single subgoal. A dry run exercises one Molmo window without motion.

1. Astra proposes a subgoal. The loop records the arm pose and locates the named objects.
2. Molmo gets up to five 3-second windows. The arm holds while Astra checks the camera
   views after each window. Connection and verification time fall outside the 15 seconds.
   A verified result advances to the next subgoal. A refusal can trigger an early handoff.
3. Astra takes over from the current scene by default. It keeps one conversation, including
   observations and action results, for up to 180 seconds. It declares
   the expected visible change in `intent` before each sequence. The laptop records this in
   `intents.jsonl`. RUA enforces its own motion limits. An admitted motion can finish after
   the deadline. A controller fault stops the loop.
4. After each Molmo window and Astra demonstration, one verifier call checks both
   the subgoal (`success`) and the whole task (`task_done`, `task_evidence`).
   Visible task completion ends the loop before another window, reset, takeover or proposal.
   The subgoal keeps its own verdict for training. Faults and unconfirmed release
   clearance take priority. Missing or uncertain task evidence cannot end the loop.
   With `--until-done`, control can return to Molmo without waiting for training reviews.
   At shutdown, the arm moves to its saved rest pose with bounded joint speed,
   acceleration and jerk, leaving the gripper opening unchanged during the return.
   Torque release requires a verified return to rest.
5. After the session and parking, the [full-video reviewer](../judging/README.md)
   sends paired camera views to Astra for each demonstration, including failed ones.
   Astra picks ranges under the exact recorded subgoal. The exporter saves the
   resulting episodes in `data/autotune/shards/<run>-cycleNNN/`. Excluded ticks and
   [discontinuous pauses](../learning/data/README.md) keep clips separate.
   An empty selection publishes nothing. Review errors leave raw logs available for retry.
   Use `--no-process` to skip training reviews, labelling and export. Use
   `--no-video-review` for the legacy sequence reviewer and exporter.

[Loop settings](../config/loop.toml) control timing, reset policy and geometry. The limit
on consecutive failed cycles counts one failure per unsuccessful demonstration.
