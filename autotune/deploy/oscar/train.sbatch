#!/usr/bin/env bash
# Fine-tune MolmoAct2 on every synced shard, gate against the parent, promote, prune.
# Submitted by autotune/deploy/laptop/train.py, which passes ROOT, MOLMO_ROOT, STEPS, BATCH, WARMUP,
# HOLDOUT_EVERY, MIN_HOLDOUT, TOLERANCE, KEEP, BASE_MODEL via --export (and partition/time/constraint).
#SBATCH --job-name=autotune-train
#SBATCH --account=default
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
set -euo pipefail
root=$(eval echo "$ROOT"); molmo=$(eval echo "$MOLMO_ROOT")
ckpt="ckpt-$(date +%Y%m%d-%H%M%S)-$SLURM_JOB_ID"
work="$root/work/$ckpt"; run_dir="$root/runs/$ckpt"; logs="$root/logs/$ckpt"; mkdir -p "$work" "$logs"
py="$root/train-env/bin/python"
export PYTHONPATH="$root/code" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
export HF_HUB_CACHE="$molmo/hub" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE="$work/hf-datasets"
export AUTOTUNE_SPLIT="$work/split.json"
parent=$(cat "$root/promoted" 2>/dev/null || echo base)
echo "checkpoint $ckpt  parent $parent  node $(hostname)  $(nvidia-smi --query-gpu=name --format=csv,noheader)"

"$py" -m autotune.learning.train.prepare --root "$root" --work "$work" \
  --holdout-every "$HOLDOUT_EVERY" --min-holdout "$MIN_HOLDOUT" | tee "$logs/prepare.json"

if [[ $parent == base ]]; then
  revision=$(cat "$molmo/hub/models--${BASE_MODEL//\//--}/refs/main")
  policy=(--policy.type=molmoact2 --policy.checkpoint_path="$BASE_MODEL" --policy.checkpoint_revision="$revision")
else
  policy=(--policy.path="$root/checkpoints/$parent/pretrained_model")
fi
common=(
  --dataset.repo_id=local/autotune_train --dataset.root="$work/dataset" --dataset.eval_split=0.01
  --policy.device=cuda --policy.dtype=bfloat16 --policy.train_mode_vlm=freeze --policy.action_mode=continuous
  --policy.norm_tag=autotune --policy.norm_stats_path="$work/train_norm.json" --policy.normalize_gripper=true
  --policy.setup_type='single so100/so101 robotic arm in molmoact2' --policy.control_mode='absolute joint pose'
  --policy.image_keys='["observation.images.cam0","observation.images.cam1"]' --policy.push_to_hub=false
  --batch_size="$BATCH" --num_workers=4 --seed=42 --trackio.enable=false --max_eval_samples=0
)
run() { srun "$py" -m autotune.learning.train.lerobot_entry "${policy[@]}" "${common[@]}" "$@"; }

# Parent's held-out loss: one step at lr 1e-12 (LeRobot rejects 0) leaves the weights unchanged, then evaluates.
run --steps=1 --eval_steps=1 --log_freq=1 --save_checkpoint=false --output_dir="$run_dir-parent" \
  --policy.optimizer_lr=1e-12 --policy.scheduler_decay_lr=0 --policy.scheduler_warmup_steps=1 \
  --policy.scheduler_decay_steps=1 2>&1 | tee "$logs/parent-eval.log" | grep -E "eval_loss|Error|Traceback" || true
rm -rf "$run_dir-parent"

# Child: fine-tune from the parent on the training episodes, evaluating on the held-out ones.
run --steps="$STEPS" --eval_steps=$((STEPS / 4)) --log_freq=20 --save_freq="$STEPS" --output_dir="$run_dir" \
  --policy.scheduler_warmup_steps="$WARMUP" --policy.scheduler_decay_steps="$STEPS" \
  2>&1 | tee "$logs/train.log" | grep -E "step:|eval_loss|Error|Traceback" || true

"$py" -m autotune.learning.train.finalize --root "$root" --ckpt-id "$ckpt" --parent "$parent" \
  --work "$work" --run-dir "$run_dir" --parent-log "$logs/parent-eval.log" --child-log "$logs/train.log" \
  --steps "$STEPS" --tolerance "$TOLERANCE" --keep "$KEEP" | tee "$logs/manifest.json"
