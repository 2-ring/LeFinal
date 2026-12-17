# deploy/oscar

Job scripts for Oscar, copied to `~/scratch/autotune/code/deploy/` by the laptop entry points
(`autotune.deploy.laptop.train` / `.serve`); you don't run them by hand.

- `setup.sh` — one-time training env (`train-env/`) on top of the base MolmoAct2 env from scripts/oscar/setup.sh.
- `train.sbatch` — fine-tune on all synced shards, gate against the parent, promote, prune (gpu, 1 GPU, ~40 GB).
- `serve.sbatch` — serve the promoted (or named) checkpoint (gpu, 1 GPU, 2 h; gpu-debug's 96 GB/user cap clashes with other Molmo servers).

The base-model server for the original rollouts remains `scripts/oscar/serve.sh` / `start.sh`.
