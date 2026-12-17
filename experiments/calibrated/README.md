# Calibrated action-expert fine-tuning · December 17, 2026

The calibrated Oscar run (preparation job 10761732, training job 10761733)
started from the converted SO-101 weights. It trained only the action expert.
The job saved checkpoints at steps 250, 500, 750 and 1,000. The team tested
step 500 on recorded inputs.

## Recovery collection

Section 3.4 describes using FT-3 task layouts for recovery collection.
Section 4.1 identifies benchmark tasks 1 and 2 as overlapping with that collection.
The [hybrid loop](../../autotune/loop/cycle.py) gives MolmoAct2 a subgoal first.
After failure, Astra demonstrates from the resulting scene. A successful subgoal
can supply a training example even if the full task remains unfinished.
The draft mentions three subtasks per task. The training split counts exported
episodes, so it cannot establish how many subtasks were attempted per task.

## Verify external recordings

The repository snapshot contains no examples, camera frames, trajectories, per-trial logs or
weights. It includes file checksums and the split and normalization parameters
used to validate the training job. Run from the code root with an external
directory containing the original `shards/` folder.

```bash
python -m experiments.calibrated.numeric "$SOURCE"
```

The verifier reads only the 94 named shards, checks the data Parquet hashes and
compares all 18,307 state and action pairs against the saved training statistics.
Each row contains five joint angles in midpoint degrees and a gripper opening in
percent. The state is measured feedback and the action is the command target.

The script calls the same [split and statistics functions](../../autotune/learning/train/prepare.py)
as the trainer. In sorted shard order, every tenth episode (zero-based IDs 9,
19, …, 109) goes into the holdout. This leaves 102 training episodes and 11
held-out episodes. It checks the [recorded split](expected_split.json) and compares
the mean, standard deviation, extrema and 1st/99th percentiles of both arrays
against [training-only normalization](expected_norm.json).

## Replay inference

A recorded-input check measures output validity, separate from task completion.
It requires an external JSON log containing `step`, `deployment`, `endpoint`,
`artifact` and `recorded_inputs`. Each record identifies a shard, frame and task,
plus the measured shape, initial joint jump in degrees (`jump_deg`) and any
rejection (`problem`). To summarize a log or replay it on a running LeRobot
server using the same artifact, use the following commands. Replay sends camera
and state inputs to the configured endpoint and never moves the arm.

```bash
python -m experiments.calibrated.inference "$LOG"
python -m experiments.calibrated.inference "$LOG" --shards "$SOURCE/shards" --endpoint tcp/127.0.0.1:17451
```

## Recreate the GPU job with the original image shards

The 94 full shards, cached models and trained checkpoints are external inputs.
Use the original
calibrated exports, including the four corrected gripper exports. Mixing earlier
gripper units changes the normalization. The [checksum manifest](shards.sha256)
lists the exact input files.

| Setting | Recorded value |
| --- | --- |
| LeRobot | v0.7.0, commit `410c095eacc0011d998a73383eb94abed2715af0` |
| Converted weights | `lerobot/MolmoAct2-SO100_101-LeRobot` at `9adadbdf2ef15c9993161d61569c8ab0cf84417f` |
| Upstream revision | `152569fe57914d97be91055800035f54e250d009` |
| Training | Seed 42, batch 16, 1,000 steps, 50 warmup steps, bfloat16, continuous actions |
| Evaluation | Every 250 steps on the fixed episode holdout |

On Brown Oscar, run the following from a checkout on a network-enabled compute
node. The scripts assume Bash, uv or Python venv, Slurm, CUDA 12.8-compatible
drivers and access to a GPU partition. Use a fresh experiment directory.
Set `SOURCE` to the directory containing the original `shards/` on Oscar.

```bash
set -e
export MOLMO_ROOT="/oscar/scratch/$USER/LeFinal/molmoact2"
export MOLMO_UPSTREAM_REVISION=152569fe57914d97be91055800035f54e250d009
bash scripts/oscar/setup.sh
root="/oscar/scratch/$USER/astra-reproduction"
bash autotune/deploy/oscar/setup.sh "$root" "$MOLMO_ROOT"
cp experiments/calibrated/{*.py,*.sbatch,*.json,shards.sha256} "$root/code/"
cp autotune/learning/train/{prepare,lerobot_entry}.py "$root/code/"
: "${SOURCE:?Set SOURCE to the parent of the original shards directory}"
cut -c67- "$root/code/shards.sha256" | rsync -a --files-from=- "$SOURCE/" "$root/"
cd "$root"
prep=$(sbatch --parsable code/prepare-astra.sbatch)
sbatch --dependency="afterok:${prep%%;*}" code/train-astra.sbatch "${prep%%;*}"
```

The launchers use the submission directory and its training environment in place
of the original team's scratch paths. [Preparation](prepare-astra.sbatch) verifies
all file hashes, merges the data, and runs the [CPU preflight](preflight.py).
[Training](train-astra.sbatch) checks the split again and [verifies the trainable
weights](astra_entry.py) before updating them. Inspect `logs/` and
`runs/astra-<job>/checkpoints/000500/pretrained_model/`. GPU execution and new
physical rollouts can vary even with a fixed seed.
