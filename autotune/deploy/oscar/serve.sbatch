#!/usr/bin/env bash
# Serve one MolmoAct2 checkpoint for autotune's VLA controller (restart-based swap: a new job per checkpoint).
# Submitted by autotune/deploy/laptop/serve.py with ROOT, MOLMO_ROOT, DEPLOYMENT and CHECKPOINT
# (a ckpt id, "promoted" for ROOT/promoted, or "base"). Listens on 127.0.0.1:(24000 + job % 18000),
# the port scripts/oscar/tunnel.py forwards.
#SBATCH --job-name=autotune-serve
#SBATCH --account=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
set -euo pipefail
root=$(eval echo "$ROOT"); molmo=$(eval echo "$MOLMO_ROOT")
ckpt=$CHECKPOINT
[[ $ckpt == promoted ]] && ckpt=$(cat "$root/promoted" 2>/dev/null || echo base)
port=$((24000 + SLURM_JOB_ID % 18000))
export HF_HUB_CACHE="$molmo/hub" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
args=(--config_path="$molmo/so101.yaml" --deployment="$DEPLOYMENT" --zenoh.listen_endpoints="[tcp/127.0.0.1:$port]")
if [[ $ckpt != base ]]; then
  model="$root/checkpoints/$ckpt/pretrained_model"
  test -s "$model/model.safetensors" || { echo "missing $model" >&2; exit 1; }
  args+=(--model.repo_or_path="$model" --model.revision=null)
fi
echo "Serving checkpoint=$ckpt deployment=$DEPLOYMENT port=$port"
exec srun "$molmo/env/bin/lerobot-policy-server" "${args[@]}"
