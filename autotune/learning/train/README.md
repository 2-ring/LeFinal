# learning/train/ — background fine-tuning  [Oscar GPU, driven from the laptop]

Fine-tunes MolmoAct2 on every shard exported by learning/data, scores parent and child on the same
held-out episodes, promotes the child within the configured loss tolerance, and keeps Oscar scratch small.

For the December 17 run, use the [calibrated recipe](../../../experiments/calibrated/README.md). It has a different split and initialization.

| Module | Runs on | Does |
|---|---|---|
| `oscar.py` | laptop | settings (`config/train.toml`), SSH, sync shards + code, submit jobs, read checkpoints |
| `prepare.py` | Oscar | merge all shards (older data replayed), fixed held-out split, norm stats (`autotune` tag) |
| `lerobot_entry.py` | Oscar | LeRobot's trainer with that split (its eval loss = held-out loss) |
| `finalize.py` | Oscar | manifest, gate (child ≤ parent × (1+tol)), `promoted` pointer, pruning |

Job: `deploy/oscar/train.sbatch` (prepare → parent eval at lr 0 → fine-tune → finalize).
Entry point: `python -m autotune.deploy.laptop.train setup|sync|submit|status`.
Oscar layout: `~/scratch/autotune/{shards,checkpoints/<ckpt_id>,promoted,code,train-env,logs}`.
