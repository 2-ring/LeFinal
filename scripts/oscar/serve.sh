#!/usr/bin/env bash
# Submit from lefinal-oscar with MOLMO_ROOT pointing to the completed setup.
#SBATCH --job-name=lefinal-live
#SBATCH --partition=gpu-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100|l40s|a6000|a40
#SBATCH --time=01:00:00
#SBATCH --output=live-%j.log
set -euo pipefail
: "${MOLMO_ROOT:?Set MOLMO_ROOT to the directory prepared by setup.sh}"
port=$((24000 + SLURM_JOB_ID % 18000))
export HF_HUB_CACHE="$MOLMO_ROOT/hub" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
server=("$MOLMO_ROOT/env/bin/lerobot-policy-server")
overrides=()
if [[ -n ${MOLMO_CHECKPOINT:-} ]]; then
    checkpoint="$MOLMO_CHECKPOINT"
    deployment="${MOLMO_DEPLOYMENT:?Set a unique name for this checkpoint}"
elif [[ ${SLURM_JOB_NAME:-} == lefinal-step250 ]]; then
    checkpoint="/oscar/scratch/$USER/LeFinal/diverse-demos-20261206/runs/10175425/checkpoints/000250/pretrained_model"
    deployment=lefinal-so101-step250
elif [[ ${SLURM_JOB_NAME:-} == lefinal-step500 ]]; then
    checkpoint="/oscar/scratch/$USER/LeFinal/setup2-expert-20261206/runs/10171315/checkpoints/000500/pretrained_model"
    deployment=lefinal-so101-step500
fi
if [[ -n ${deployment:-} ]]; then
    test -s "$checkpoint/model.safetensors"
    echo "Serving $deployment from $checkpoint"
    server=(srun "${server[@]}")
    overrides=("--deployment=$deployment" "--model.repo_or_path=$checkpoint" --model.revision=null)
fi
exec "${server[@]}" \
    --config_path="$MOLMO_ROOT/so101.yaml" \
    --zenoh.listen_endpoints="[tcp/127.0.0.1:$port]" ${overrides[@]+"${overrides[@]}"}
