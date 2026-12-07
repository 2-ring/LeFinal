# policies/vla/ — MolmoAct2

Observe → request an action chunk from the remote MolmoAct2 server (client.py) → skip stale steps → safety (safety.py) → convert units → stream through RUA's stream_joints (controller.py).

Runs on the laptop; the model runs on Oscar. Settings: config/vla.toml (VLA_ENDPOINT / VLA_DEPLOYMENT switch checkpoints). Interface: `VLAController(dry_run=...).attempt(session, goal, max_seconds)`.

An attempt stops with an error if a camera (e.g. the wrist) is unavailable; chunks that are non-finite, too stale, or whose first step jumps more than max_start_jump_deg are not played.
