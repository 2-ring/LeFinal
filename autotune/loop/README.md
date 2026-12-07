# loop/ — the improvement loop

attempt.py (built): one judged attempt — observe, controller acts within a bound, observe, verify, record to attempts.jsonl.
Still to build: per sub-goal, VLA attempts (bounded) → verifier → rule decides retry vs Astra takeover from the current state → Astra demos go to learning/data and training.

Runs on the laptop. Settings: config/loop.toml. Today autotune.deploy.laptop.run_robot does a plain in-order fallback over attempt().
