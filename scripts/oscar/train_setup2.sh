#!/usr/bin/env bash
#SBATCH --job-name=molmo-setup2
#SBATCH --account=default
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100|l40s|a6000|a40
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=train-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root="/oscar/scratch/$USER/LeFinal/molmoact2"
export HF_HUB_CACHE="$root/hub" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE="$PWD/hf-datasets" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
dataset_root="${DATASET_ROOT:-$PWD/molmo_setup2}"
norm_tag="${NORM_TAG:-setup2}"
checkpoint="allenai/MolmoAct2-SO100_101"
revision="${MOLMO_UPSTREAM_REVISION:-$(cat "$HF_HUB_CACHE/models--allenai--MolmoAct2-SO100_101/refs/main")}"
nvidia-smi --query-gpu=name,memory.total --format=csv
exec srun "$PWD/train-env/bin/python" -c '
import sys
import torch
assert torch.cuda.is_available(), "CUDA initialization failed"
print("CUDA verified:", torch.cuda.get_device_name(), torch.ones(1, device="cuda").item(), flush=True)
from lerobot.scripts.lerobot_train import main
main()
' \
  --dataset.repo_id="local/$(basename "$dataset_root")" --dataset.root="$dataset_root" --dataset.eval_split=0.2 \
  --policy.type=molmoact2 --policy.checkpoint_path="$checkpoint" --policy.checkpoint_revision="$revision" \
  --policy.device=cuda --policy.dtype=bfloat16 --policy.train_mode_vlm=freeze --policy.action_mode=continuous \
  --policy.norm_tag="$norm_tag" --policy.norm_stats_path="$dataset_root/train_norm.json" --policy.normalize_gripper=true \
  --policy.setup_type='single so100/so101 robotic arm in molmoact2' --policy.control_mode='absolute joint pose' \
  --policy.image_keys='["observation.images.cam0","observation.images.cam1"]' \
  --policy.scheduler_warmup_steps=50 --policy.scheduler_decay_steps=1000 --policy.push_to_hub=false \
  --batch_size=16 --num_workers=4 --steps=1000 --seed=42 --log_freq=10 --eval_steps=250 --save_freq=250 \
  --max_eval_samples=256 --trackio.enable=false --output_dir="$PWD/runs/$SLURM_JOB_ID"
