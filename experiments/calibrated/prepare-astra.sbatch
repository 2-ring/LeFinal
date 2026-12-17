#!/usr/bin/env bash
#SBATCH --job-name=astra-prepare
#SBATCH --account=default
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 077
root="${SLURM_SUBMIT_DIR:?submit from the experiment directory}"
cd "$root"
code="$root/code"
molmo="/oscar/scratch/$USER/LeFinal/molmoact2"
py="$root/train-env/bin/python"
export HF_HUB_CACHE="$molmo/hub" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_DATASETS_DISABLE_PROGRESS_BARS=1
revision=9adadbdf2ef15c9993161d61569c8ab0cf84417f
export ASTRA_POLICY="$HF_HUB_CACHE/models--lerobot--MolmoAct2-SO100_101-LeRobot/snapshots/$revision"
test -s "$ASTRA_POLICY/model.safetensors"
work="$root/work/astra-$SLURM_JOB_ID"
out="$root/runs/astra-$SLURM_JOB_ID"
mkdir -p "$work"
export HF_DATASETS_CACHE="${TMPDIR:-/tmp}/astra-cache-$USER-$SLURM_JOB_ID" AUTOTUNE_SPLIT="$work/split.json"
echo "Base: $ASTRA_POLICY"
echo "Gripper calibration fixed, held-out episodes 9,19,...,109. Save and evaluate every 250."
mkdir -p "$HF_DATASETS_CACHE"
sha256sum --check --quiet "$code/shards.sha256"
echo 'Astra shard checksums passed'
"$py" "$code/prepare.py" --root "$root" --work "$work" --holdout-every 10 --min-holdout 1
"$py" - "$work" "$code" <<'PY'
from pathlib import Path
import sys, json
work, code = map(Path, sys.argv[1:])
split = json.loads((work/'split.json').read_text())
assert split == json.loads((code/'expected_split.json').read_text()), 'Unexpected split'
print('Using',len(split['train']),'training and',len(split['holdout']),'held-out episodes.')
PY
"${py}" "$code/preflight.py" \
  --policy.path="$ASTRA_POLICY" --policy.checkpoint_revision=152569fe57914d97be91055800035f54e250d009 \
  --dataset.repo_id=local/autotune_train --dataset.root="$work/dataset" --dataset.eval_split=0.1 \
  --policy.device=cpu --policy.dtype=bfloat16 --policy.train_mode_vlm=freeze --policy.action_mode=continuous \
  --policy.joint_signs=null --policy.joint_offsets=null --policy.normalize_gripper=true \
  --policy.norm_tag=autotune --policy.norm_stats_path="$work/train_norm.json" \
  --policy.push_to_hub=false --trackio.enable=false --batch_size=16 --num_workers=4 --seed=42 \
  --steps=1000 --policy.scheduler_warmup_steps=50 --policy.scheduler_decay_steps=1000 \
  --log_freq=10 --eval_steps=250 --max_eval_samples=0 --save_freq=250 --output_dir="$out"
