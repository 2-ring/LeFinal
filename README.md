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

## Recreate the paper’s tables and Figure 1

Run this command from the repository root to generate the tables and chart from the percentages reported in the paper.

```bash
python3.12 experiments/benchmark/summarize.py --figure figure1.svg
```

Datasets, recordings, model weights and credentials are excluded. Live robot experiments require calibrated hardware and a compatible RUA station.
