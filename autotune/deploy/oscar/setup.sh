#!/usr/bin/env bash
# One-time Oscar setup for autotune training (login node; ~1-2 min). Needs the base MolmoAct2 env
# and model cache from scripts/oscar/setup.sh (MOLMO_ROOT). Creates ROOT/train-env: a venv that
# reuses the pinned CUDA/Molmo packages and adds the dataset stack (as scripts/oscar/setup_training.sh).
# Usage: bash setup.sh ROOT MOLMO_ROOT
set -euo pipefail
root=$(eval echo "${1:?ROOT}"); molmo=$(eval echo "${2:?MOLMO_ROOT}")
mkdir -p "$root"/{shards,checkpoints,work,runs,logs,code}
uv="$molmo/bootstrap/bin/uv"
if [[ ! -x "$uv" ]]; then uv=$(command -v uv); fi
export UV_CACHE_DIR="$HOME/scratch/lefinal-cache/uv"
"$uv" venv --allow-existing --python "$molmo/env/bin/python" "$root/train-env"
site=$("$root/train-env/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
echo "$molmo/env/lib/python3.12/site-packages" > "$site/molmo-runtime.pth"
"$molmo/env/bin/python" - > "$root/train-env/constraints.txt" <<'PY'
from importlib.metadata import version
for package in ("numpy", "huggingface-hub", "packaging", "fsspec"):
    print(f"{package}=={version(package)}")
PY
"$uv" pip install -q -c "$root/train-env/constraints.txt" --python "$root/train-env/bin/python" \
  'datasets>=4.8,<6' 'pyarrow>=21,<30' 'pandas>=2,<3' 'jsonlines>=4,<5' 'av>=15,<16'
"$root/train-env/bin/python" -c "import lerobot.scripts.lerobot_train, pandas; print('train-env ready')"
