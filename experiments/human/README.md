# Human demonstration experiments · section 3.1

The three experiments initialize the continuous MolmoAct2 action expert from
the SO-101 base model and freeze the vision-language backbone. Use a separate
export directory and job per method.

| Method | Demonstrations reported | Scene design |
| --- | ---: | --- |
| FT-1 | 20 | Red tape at one fixed location, clear bin |
| FT-2 | 20 | Red tape and purple cube, four object positions, two containers, two goal positions, some distractors |
| FT-3 | 48 | Two objects, three starting positions, bin or plate, two plate positions, three repetitions per selected layout |

## Prepare external demonstrations

The code expects recordings and task labels supplied separately. Run these
commands from the code root using Python 3.12 with the main dependencies.

- **FT-1.** [prepare_molmo_demos.py](../../scripts/prepare_molmo_demos.py) reads
  `data/so101/pick_place_setup2/originals/`, the episode manifest in
  `data/setup2_training/episodes/` and the original hardware calibration record
  under `data/robot_runs/`. Pass the project containing that data and a new output
  path. An existing prepared `molmo_setup2` export can be used directly.
- **FT-2 and FT-3.** Run [prepare_diverse_molmo.py](../../scripts/prepare_diverse_molmo.py)
  separately on each selected set. Each root contains `diverse_demos/compact/episode_*/`
  with synchronized joint arrays and views, and `demo_labels/diverse_demos.json`
  mapping source episode numbers to instructions. The exporter also accepts
  recorded originals with session metadata. It writes `molmo_diverse_demos/`.
  [Recording](../../scripts/record_demos.py) and [labeling](../../scripts/label_demos.py)
  source describe collection. The recorder depends on the original Hiwonder
  LeRobot environment. It is separate from the Python 3.12 analysis environment.

```bash
python scripts/prepare_molmo_demos.py "$FT1_PROJECT" "$FT1_EXPORT"
python scripts/prepare_diverse_molmo.py --data-dir "$FT2_SOURCE"
python scripts/prepare_diverse_molmo.py --data-dir "$FT3_SOURCE"
```

The exporter aligns overhead and wrist views to a 30 Hz timeline and uses
224 × 224 RGB images. Five joint coordinates use midpoint degrees and the
gripper uses percent. The FT-1 split holds out four episodes. Diverse exports
reserve the last ceil(20%) per instruction after seeded ordering. Normalization
uses training episodes only.

The validator checks the demonstration counts in Section 3.1 and rejects
mismatched inputs. The exact FT-2 and FT-3 episode selections, splits and
evaluation checkpoints remain unverified. An exact rerun requires those records.

## Train and serve

Use Brown Oscar with the base environment prepared as in the
[calibrated training guide](../calibrated/README.md). From the checkout on
Oscar, set `METHOD` to `FT-1`, `FT-2` or `FT-3`, and `DATASET_ROOT` to the
absolute path of that method's prepared LeRobot export. The validator prints
the appropriate normalization tag. Use Bash.

```bash
set -e
export DATASET_ROOT METHOD
export MOLMO_UPSTREAM_REVISION=152569fe57914d97be91055800035f54e250d009
NORM_TAG=$(python3 experiments/human/validate.py "$METHOD" "$DATASET_ROOT")
export NORM_TAG
repo="$PWD"
work="/oscar/scratch/$USER/Professor-Astra/$METHOD"
mkdir -p "$work"
cd "$work"
bash "$repo/scripts/oscar/setup_training.sh"
sbatch "$repo/scripts/oscar/train_setup2.sh"
```

The shared launcher uses bfloat16, batch 16, seed 42, 50 warmup steps and
1,000 updates. It saves and evaluates every 250 steps. Record the chosen
checkpoint and job ID for each trial. The paper does not identify every
evaluation step.

For serving, set `MOLMO_ROOT` as in the base setup. From the repository root,
submit `sbatch scripts/oscar/serve.sh` with `MOLMO_CHECKPOINT` pointing to a
checkpoint's `pretrained_model/` directory and `MOLMO_DEPLOYMENT` set to a
unique name. Unset both for base weights. The server listens on the compute
node at port `24000 + job_id % 18000`. Use [the tunnel](../../scripts/oscar/tunnel.py)
with an existing Oscar SSH master. Point the client to the local port and the
same deployment name. See the [evaluation guide](../benchmark/README.md).
