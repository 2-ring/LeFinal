# policies/vla/ — MolmoAct2

Observe → request an action chunk from MolmoAct2 → decode the base gripper close → validate the full prediction → skip stale steps → check the first jump and limit speed → convert units → stream through RUA.

The controller runs on the laptop and the model runs on Oscar. See `config/vla.toml` for settings. Use `VLA_ENDPOINT` and `VLA_DEPLOYMENT` to switch checkpoints.

The client passes `connect_timeout_s` to the LeRobot handshake, including Zenoh connection establishment, and bounds the overall wait separately. Startup time is outside the motion window. Each inference request has its own `infer_timeout_s`. The attempt log includes the endpoint, connection time and error phase.

The pinned `lefinal-so101` checkpoint's lower gripper quantile is −0.30165568%. With `decode_base_close = true`, sustained near-zero closes in this deployment map to the calibrated closed target. Each adjusted value must be at or above that quantile, within 0.37 percentage points of the closed target, and next to another near-closed sample. The controller logs the original gripper series, adjusted count and floor in `vla.jsonl`.

The deployment name, semantics and server-reported artifact hash must all match the base checkpoint in `safety.py`. Check `details.artifact_identity` in `attempts.jsonl` when switching servers. Other checkpoints use strict validation without this mapping. Set `decode_base_close = false` for strict validation on the base deployment too.

`safety.py` checks all six motors at every decoded step, including the skipped prefix and unused tail. It uses the follower calibration in policy units and restricts gripper travel to what RUA can command. Limits are inclusive. If LeRobot's float32 encoding rounds a limit outward, the controller maps only that exact encoding back to the calibrated endpoint. Any remaining out-of-range or non-finite value rejects the whole chunk before conversion. The controller records the reason and finite rejected predictions in `vla.jsonl`.

On rejection the controller ends any active stream, checks the station and replans from fresh feedback. Within the attempt budget it allows up to `max_rejected_replans` retries after the first rejection. A valid chunk resets the counter. On repeated rejection, the hybrid loop checks the subgoal and can hand off to Astra if the station is healthy and the subgoal is incomplete. A hardware fault stops the run.
