# LeFinal: SO-101 Teleoperation

Setup and teleoperation for our SO-101 leader/follower arms, with wrist and
stand cameras. Run project commands from this repository's root folder.

## 1. Install

Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate so101
```

Extract the team's Hiwonder `lerobot.zip` into a separate folder. Inside that
folder (containing LeRobot's `pyproject.toml`), run:

```bash
python -m pip install -e ".[feetech]"
```

Keep that source folder in place, then return to this repository. Keep the
`so101` environment active when using the scripts.

## 2. Set Up the Hardware

Connect both arms' USB cables and power supplies, and connect the cameras.

```bash
python scripts/setup_config.py
```

Follow the prompts to name the arms and identify their ports. Unplug only the
arm requested, then reconnect it to the same USB socket.

For cameras, run the printed `open` command to inspect the preview images.
Assign the follower-mounted camera to `wrist` and the external task camera to
`stand`. Answer `n` to the camera question to run without cameras.
On macOS, setup saves each selected camera's device ID. Teleoperation uses
that ID to find the camera even if its OpenCV index changes. If you move a
camera to a different USB port, rerun `python scripts/setup_config.py --cameras-only`.

Setup saves `config.env` and starts guided calibration for any arm missing its
calibration file. Follow the prompts to position and manually move each arm.
Existing calibration files are reused. During calibration, Rerun shows the configured
wrist and stand cameras.

## 3. Teleoperate

```bash
bash scripts/teleoperate.sh
```

Move the leader to control the follower. Camera feeds appear in Rerun when
configured. Press **Ctrl+C** to stop.

## Repeat Individual Steps

| Task | Command |
| --- | --- |
| Update cameras only | `python scripts/setup_config.py --cameras-only` |
| Create missing calibrations using saved ports | `python scripts/setup_config.py --calibration-only` |
| Recalibrate follower | `bash scripts/calibrate.sh follower` |
| Recalibrate leader | `bash scripts/calibrate.sh leader` |
| Teleoperate without cameras | `bash scripts/teleoperate.sh --no-cameras` |

The recalibration commands offer Enter to reuse an existing calibration or `c`
followed by Enter to redo it.

## Shared and Local Files

- Commit `calibration/follower/` and `calibration/leader/` JSON files for the
  team's physical arms. Each filename must match its arm ID in `config.env`.
- Keep `config.env` local; ports and camera indices differ between computers.

Original hardware notes are in [docs/setup-notes.md](docs/setup-notes.md).

## Run Molmo on Oscar

After hardware setup, create the rollout environment on the Mac and copy the
server files to your Oscar account. Replace `YOUR_ID` with your Oscar username.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install 'lerobot[core-scripts,feetech,remote]==0.7.0' 'transformers>=5.22,<5.23'
export OSCAR_LOGIN=YOUR_ID@ssh.ccv.brown.edu
ssh "$OSCAR_LOGIN" 'mkdir -p ~/lefinal-oscar'
scp scripts/oscar/{setup.sh,serve.sh,so101.yaml} "$OSCAR_LOGIN:lefinal-oscar/"
```

Once per installation, run this on an Oscar compute node with internet access
to install the server and cache the model weights:

```bash
cd ~/lefinal-oscar
MOLMO_ROOT="/oscar/scratch/$USER/LeFinal/molmoact2" bash setup.sh
```

On the Mac, set `OSCAR_LOGIN` in each new launcher shell and run
`bash scripts/oscar/start.sh`. It reuses an active Molmo job or submits a
one-hour GPU job. Keep that terminal open after it reports ready.

In a second Mac terminal, run `.venv/bin/python scripts/rollout_molmo.py`.
Check the stand and wrist views in Rerun, then type `/start` to move the arm
or `/stop` to end the rollout. The default task is “Pick up the red roll of
tape.” Pass `--task "your instruction"` to change it.

For operator-triggered Astra recovery with gripper-current feedback, set
`OPENAI_API_KEY` in your local environment or `config.env` and launch:

```bash
.venv/bin/python scripts/rollout_molmo.py --coach without-demo --gripper-feedback current
```

Type `/stuck` to send recent stand and wrist views to Astra. Run logs stay
under `data/live_red_object/`. The [experiment notes](docs/experiments.md) cover
the playback-length results, intervention controls, reference video, and gripper feedback modes.
