# loop/ — the improvement loop

One sub-goal cycle (cycle.py): propose (propose.py, fixed vocabulary in vocabulary.py) → snapshot (snapshot.py, objects located by scene.py) → VLA attempt → judge (geometry + VLM) → on failure reset (reset.py: Astra re-places objects, one batched human request, arm back to the snapshot joints, restored state checked) → Astra demo of the same sub-goal. attempt.py is one judged, bounded attempt with any controller.

Runs on the laptop. Settings: config/loop.toml (tolerances, reach band, known objects). Entry: `python -m autotune.deploy.laptop.run_cycle "task" [--subgoal ...] [--dry-run]`. Every phase is in the run's attempts.jsonl. Still to build: chaining cycles over a whole task and the background fine-tune hand-off.
