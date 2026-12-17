# Professor Astra

**VLM-guided policy adaptation for robot manipulation**

Brown University · CSCI 2470 · Fall 2026

Rohit Chawla, Zyad Shahrli, Ilan Eliashberg and Lucas Kover Wolf

Astra breaks a task into smaller steps for the SO-101 robot arm. MolmoAct2 tries each step first. If it fails, Astra demonstrates how to recover. We use these demonstrations to fine-tune MolmoAct2’s action expert.

## Setup and tests

Use Python 3.12 and FFmpeg with H.264 support.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q -rs autotune/tests tests
```

Offline tests run without a robot, GPU or API key. Tests that require the station SDK are skipped when it’s unavailable.

## Running the experiments

- **Training** — Follow the README in `experiments/human/` for human demonstrations or `experiments/calibrated/` for Astra recovery demonstrations.
- **Evaluation** — Choose a method in `experiments/benchmark/README.md` and use its runner and task settings. For robot setup, see `docs/hardware.md`.

Training requires a GPU. Live runs require calibrated hardware. The Astra harness also requires API access and a compatible RUA station. Datasets, recordings, model weights and credentials are excluded.
