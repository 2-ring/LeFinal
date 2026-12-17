#!/usr/bin/env bash
# Run once in the training job's working directory on OSCAR.
set -euo pipefail
root="/oscar/scratch/$USER/LeFinal/molmoact2"
uv="$root/bootstrap/bin/uv"
if [[ ! -x "$uv" ]]; then uv=$(command -v uv); fi
export UV_CACHE_DIR="$HOME/scratch/lefinal-cache/uv"
"$uv" venv --allow-existing --python "$root/env/bin/python" train-env
site=$(train-env/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
# Reuse pinned CUDA and Molmo packages, and install the dataset stack separately.
echo "$root/env/lib/python3.12/site-packages" > "$site/molmo-runtime.pth"
"$root/env/bin/python" - <<'PYVERS' > train-runtime-constraints.txt
from importlib.metadata import version
for package in ("numpy", "huggingface-hub", "packaging", "fsspec"):
    print(f"{package}=={version(package)}")
PYVERS
"$uv" pip install -c train-runtime-constraints.txt --python train-env/bin/python 'datasets>=4.8,<6' 'pyarrow>=21,<30' \
  'pandas>=2,<3' 'jsonlines>=4,<5' 'av>=15,<16'
train-env/bin/python -m lerobot.scripts.lerobot_train --help >/dev/null
