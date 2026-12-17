# Professor Astra
### VLM-guided policy adaptation for robot manipulation

**Brown University · CSCI 2470 · Fall 2026**

Rohit Chawla, Zyad Shahrli, Ilan Eliashberg and Lucas Kover Wolf

[GitHub](https://github.com/2-ring/LeFinal/tree/main) · [Benchmark](experiments/benchmark/README.md) · [Human demonstrations](experiments/human/README.md) · [Astra recovery training](experiments/calibrated/README.md)

Can a vision-language model teach a robot policy to recover from mistakes?
Astra proposes a subgoal for the SO-101 arm. MolmoAct2 tries it first.
If the attempt fails, Astra can demonstrate the subgoal from the current scene.
We use these corrections to fine-tune the action expert while keeping the
vision-language backbone frozen.

## Recalculate the paper tables and Figure 1

From the repository root, run the following with Python 3.12.
This step uses only the standard library.

```bash
python3.12 experiments/benchmark/summarize.py --figure figure1.svg
```

The script prints Tables 1–3 and the two additional controls, and writes
a vector chart for Figure 1. It calculates seen, unseen and overall rates
from the paper's published task percentages. To evaluate independent trials,
use `--trials path/to/trials.csv` with the [scoring protocol](experiments/benchmark/README.md).
The paper's timing comparison is qualitative.

## Experiment map

| Paper | Method | Overall success | Implementation |
| --- | --- | ---: | --- |
| §3.1, Table 1 | Base MolmoAct2 | 0% | [LeRobot rollout](scripts/rollout_molmo.py) with base [model configuration](scripts/oscar/so101.yaml) |
| §3.1, Table 1 | FT-1 · fixed task | 13.3% | [Fixed-task preparation](scripts/prepare_molmo_demos.py) and [expert training](scripts/oscar/train_setup2.sh) |
| §3.1, Table 1 | FT-2 · varied tasks | 6.7% | [Diverse preparation](scripts/prepare_diverse_molmo.py), 20 reported demonstrations |
| §3.1, Table 1 | FT-3 · diverse tasks | 23.3% | [Diverse preparation](scripts/prepare_diverse_molmo.py), 48 reported demonstrations |
| §§3.2, 4.2 | Direct Astra joint commands | 0% | [Joint controller](scripts/astra_control.py) via `--astra-only` |
| §4.3 | Base MolmoAct2 with corrective prompts | 0% | [Astra coach](scripts/astra_coach.py) via `--coach without-demo` |
| §4.2, Table 3 | Astra harness | 50% | [Astra controller](autotune/policies/vlm/controller.py) and [grounding tools](autotune/policies/vlm/tools/) |
| §3.3, Table 3 | Harness + human FT | 43.3% | [Hybrid loop](autotune/loop/cycle.py) with a human-trained policy |
| §3.4, Table 3 | Harness + Astra FT | 56.7% | [Hybrid loop](autotune/loop/cycle.py) with the [recovery-trained expert](experiments/calibrated/train-astra.sbatch) |

## Offline tests

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q -rs autotune/tests tests
```

The submitted tests use synthetic inputs, mock model calls and simulated
hardware. They check scoring, control handoff, calibration geometry, action
limits, video selection, dataset export and the training split. No API key,
GPU, recordings or robot are needed. Video encoding uses FFmpeg with H.264
support. The laptop environment was tested on Apple Silicon macOS.

The base environment skips tests that import the external station SDK.
Pytest lists those skips with `-rs`. See the [station requirements](docs/hardware.md#rua-station-astra-and-vla-control)
before running the full suite.

## Training and physical evaluation

- **Human demonstrations.** Follow the [FT-1, FT-2 and FT-3 instructions](experiments/human/README.md)
  for external input formats, dataset checks, the shared Oscar job and checkpoint serving.
- **Recovery demonstrations.** The [verifier](autotune/judging/verifier.py)
  checks progress between Molmo windows. The [cleaner](autotune/learning/data/clean.py)
  trims holds and aligns camera views, state and next-tick commands. The
  [video reviewer](autotune/judging/video_review.py) selects motion segments.
  The [exporter](autotune/learning/data/video_export.py) saves LeRobot shards
  under the original subgoal. See the [calibrated job](experiments/calibrated/README.md)
  for the fixed split, normalization checks, model revisions and GPU commands.
- **Physical evaluation.** The [evaluation guide](experiments/benchmark/README.md)
  maps methods to controller arguments. The optional [robot dependencies](requirements-robot.txt)
  cover supervised LeRobot rollouts. The Astra harness uses station interfaces
  removed from current Hebbian RUA releases. Its source is included for review.
  Running it on hardware requires a validated station integration. No obsolete
  RUA SDK is bundled or pinned.

## Working with the full system

1. Follow the [hardware guide](docs/hardware.md) for leader and follower setup.
   The [Hiwonder environment](environment.yml) is separate from the Python 3.12
   rollout environment. Calibrate your own arm and cameras before motion.
   Review the [station configuration](autotune/robot/station/README.md),
   [camera validation](autotune/robot/sensing/README.md) and
   [laptop controls and parking](autotune/deploy/laptop/README.md).
2. For live evaluation, [set up Oscar and the SSH tunnel](docs/hardware.md#run-molmo-on-oscar).
   Use the [benchmark guide](experiments/benchmark/README.md) to select the runner,
   checkpoint and task. Astra calls require API access and may send camera images.
3. To inspect external [recordings](autotune/robot/recording/README.md), set
   `RUN` to a run directory. Use `python -m autotune.deploy.laptop.process_run "$RUN" --no-verify`
   for segmentation. With matching saved reviews, use
   `python -m autotune.learning.data.video_export "$RUN" --cached-only`
   to export without new Astra calls. See [data processing](autotune/learning/data/README.md).
4. For the paper's recovery experiment, use the [calibrated job](experiments/calibrated/README.md)
   with every tenth episode held out. The separate [iterative trainer](autotune/learning/train/README.md)
   holds out every fifth episode by default. Its [configuration](autotune/config/train.toml)
   sets a 2% loss tolerance for promoting a checkpoint to [serving](autotune/learning/serve/README.md).

The submission contains code, configurations, checksums, calibration parameters
and licenses. All datasets, individual trial logs, recordings, trained weights
and credentials are external. Recomputing aggregates and passing the offline
tests do not establish that a new robot run will match the paper.

Built with [LeRobot](https://github.com/huggingface/lerobot/tree/v0.7.0),
[MolmoAct2](https://huggingface.co/lerobot/MolmoAct2-SO100_101-LeRobot) and
[Hebbian Robotics](https://github.com/Hebbian-Robotics/rua) tools
([license](autotune/licenses/RUA-LICENSE)).
