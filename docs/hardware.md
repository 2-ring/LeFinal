# SO-101 hardware and operator guide

[Project overview and offline reproduction](../README.md)

Sections 1–3 describe the original Hiwonder teleoperation environment. Use the separate Python 3.12 environment for the RUA station and hybrid loop. The saved arm and camera calibrations belong to the original setup. Verify calibration, workspace clearance and access to the power switch before operating the arm.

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

## Record diverse teleoperation demos

With the `so101` environment active, position the arms and objects for the demo, then run:

```bash
python scripts/record_demos.py
```

Recording starts when the arms and cameras connect. Press **Right Arrow** to
finish and save the demo, or **Left Arrow** to discard the current attempt and
retry. Between demos, move the leader to reset the scene. Press **Right Arrow**
when ready to record again. Press **Esc** during reset to end the session, or
during recording to save the current demo and end the session.

Each demo has a 60-second limit by default. To stop after five saved demos of up
to two minutes each, run `python scripts/record_demos.py --episodes 5 --seconds 120`.
Assign task labels after recording with the labeling script below.

Each saved episode goes into `diverse_demos/compact/` under the selected data
directory. During recording, both camera views are resized to 224×224 with
area interpolation. At save time, the recorder aligns the stand view, independently
timed wrist view, measured joints, and sent commands to Molmo's 30 Hz clock.
Each episode contains a lossless side-by-side video for labeling and training
and a joint array in midpoint degrees (gripper in percent). Existing full-resolution
episodes can still be labeled and exported alongside the compact episodes.

## Label recorded demos

```bash
/opt/anaconda3/envs/so101/bin/python scripts/label_demos.py
```

Watch each episode with the stand view on the left and wrist view on the right.
After the player closes, type the task instruction in the terminal and press Enter.
At the label prompt, use `/replay`, `/skip`, or `/quit`. Each submitted label is
saved immediately in `data/demo_labels/diverse_demos.json`, keyed by episode
index. Running the script again resumes with the first unlabeled episode.

For numbered choices from each episode's first frame, run:

```bash
python scripts/label_demos.py --data-dir ../LeFinal_Dataset_2 --first-frame
```

The window shows both views and preselects a saved or suggested label when available.
Press Enter to confirm and advance. Press 1–4 or click a label to change the
selection, then confirm with Enter. Left Arrow goes back, S skips, and Q quits.
Each confirmation saves immediately, and restarting resumes with unconfirmed episodes.
Suggestions are read from `demo_labels/diverse_demos.suggestions.json`.

### Record a separate dataset

From the project root, use the same parent directory for recording, labeling,
and preparing the training data. For example:

```bash
DATA_DIR="../LeFinal_Dataset_2"
python scripts/record_demos.py --data-dir "$DATA_DIR" --episodes 5 --seconds 120
python scripts/label_demos.py --data-dir "$DATA_DIR"
.venv/bin/python scripts/prepare_diverse_molmo.py --data-dir "$DATA_DIR"
```

Set the episode count for each session, or omit `--episodes` to record until
Esc. Later recording sessions append to that directory's `diverse_demos/`.
Finish recording and labeling before exporting. The export reserves 20% of
each task's demos (rounded up) for validation.

To train on Oscar, copy the exported `molmo_diverse_demos/` directory and
the updated `train_setup2.sh` to your Oscar training workspace. From the
workspace containing `train-env/`, submit the same training configuration:

```bash
DATASET_ROOT="$PWD/molmo_diverse_demos" NORM_TAG=molmo_diverse_demos sbatch train_setup2.sh
```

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

Original hardware notes are in [docs/setup-notes.md](setup-notes.md).

## Run Molmo on Oscar

After hardware setup, create the rollout environment on the Mac and copy the
server files to your Oscar account. Replace `YOUR_ID` with your Oscar username.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-robot.txt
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
under `data/live_red_object/`. The [experiment notes](experiments.md) cover
the playback-length results, intervention controls, reference video, and gripper feedback modes.

### Setup-2 step 500 checkpoint

To serve the action expert from training job 10171315, run
`bash scripts/oscar/start.sh --step500` with `OSCAR_LOGIN` set.
This uses the launcher installed in `~/lefinal-oscar-step500` on OSCAR
and forwards the checkpoint's deployment to local port 17449.
In a second terminal, run:

```bash
.venv/bin/python scripts/rollout_molmo.py --step500 --no-handoff
```

The task defaults to “Pick up the red tape roll and place it in the clear bin.”
Check both camera views and type `/start` when ready.

### Direct controller handoff

Ordinary rollouts start with Molmo and include direct controller handoff. With the Oscar tunnel ready, launch a 60-second run:

```bash
.venv/bin/python scripts/rollout_molmo.py --duration 60
```

Set `OPENAI_API_KEY` in the shell or local `config.env` to use Astra.
Type `/start` to begin with Molmo. Type `/astra` to give Astra direct control
of the five arm joints and gripper. Type `/molmo` to resume Molmo from a
fresh observation, or `/stop` to end the session. Switch as often as needed.
While Molmo is running, type `/stuck` to hold at the next chunk boundary.
Astra reviews recent stand and wrist views and gripper history, then prints one
corrective prompt. Molmo executes it for up to 12 chunks before resuming the
original task. The session clock continues during the request. Each correction
is saved in its own subdirectory of the run folder.
The default limit is 30 seconds, including inference waits and controller switches.
Explicit `--handoff` selects an operator-ended run unless you supply a duration.
Use `--no-handoff` for the original Molmo playback. Coaching and gripper-feedback
experiments keep their existing session commands unless you explicitly select a compatible handoff mode.

Astra sees both camera views, the task, measured joint angles and gripper opening.
Each decision can move each arm joint anywhere within its calibrated range and set
the gripper to any opening from 0 to 100%. Moves take half a second. The arm holds during inference.
Astra is instructed to request a hold only when it observes that the task is complete.
A completion hold or rejected reply leaves Astra selected and the arm holding.
To retry, switch to Molmo and back. A revoked request can finish in the background
but its reply is discarded. The next Astra request waits for that call to finish.
Controller changes and Astra decisions appear in the run's `events.jsonl`.

## RUA station (Astra and VLA control)

The experiments used [RUA](https://github.com/Hebbian-Robotics/rua) 0.1.11
to run the follower and cameras. The SDK, station CLI and media companion
are external. Current releases have changed the station contract. Installing
the Python requirements alone does not provide a working station.
The original Python interface can be checked without moving the arm.

```bash
.venv/bin/python -c "from hebbian_rua import StationClient; from hebbian_rua.client.contract.station_api import StationStreamJointsCommand"
```

The macOS camera helper requires Clang. Validate the station integration,
calibration and safety guards before issuing any motion commands.

Everything here lives in `autotune/`; runtime data in `data/autotune/`. Station and camera
settings: `autotune/config/robot.toml`; station profile:
`autotune/robot/station/so101.toml`. Day-to-day:

| Task | Command |
| --- | --- |
| Write the servo gains RUA expects (after any LeRobot script) | `.venv/bin/python -m autotune.robot.station.set_gains` |
| Start / stop / check the station | `bash autotune/deploy/laptop/station.sh start` · `stop` · `status` |
| Test an empty gripper with the arm supported, disabled and clear | `.venv/bin/python -m autotune.robot.station.check_gripper --empty` |
| Park slowly, verify rest, then release torque | `.venv/bin/python -m autotune.robot.station.park` |

Gotchas we hit:

- **Mac station.** The launcher reads `FOLLOWER_ID`, `FOLLOWER_PORT` and `MACOS_CAMERA_IDS`
  from the laptop's `config.env`. It passes the saved USB camera IDs directly to RUA because
  numeric indices can change between launches. If you move a camera to another USB port,
  run `python scripts/setup_config.py --cameras-only` to update its ID. Station start and
  status check the stand calibration resolution and the Mac wrist feed (640×480).
- **Cameras need separate USB connections.** RUA opens the stand camera at 1280×720 MJPG;
  with the YUYV-only wrist camera on the same hub there is not enough bandwidth
  (`No space left on device`). Put the stand camera on a laptop port of its own.
- **Leave the `uvcvideo` quirks at default** (`4294967295`). The bandwidth quirk (128)
  truncates the wrist camera's frames into green stripes.
- **Wrist camera frame interval.** The station sets `camera_settings.wrist_fps` in
  `autotune/config/robot.toml` (15 fps). On Linux it corrects the 0/1 interval before opening.
  On macOS the launcher uses Apple command line tools to build a small AVFoundation helper
  for RUA 0.1.11. The wrist worker applies the rate about a second after opening, including
  after reconnects. Station start and status check the rate using capture timestamps.
  Restart the station after changing the setting. If you upgrade RUA, verify that the
  worker still uses `__capture wrist <device-id>` and check the measured rate.
- **Startup hold goals differ.** Compare the measured and requested positions in motor order
  (pan, lift, elbow, wrist flex, wrist roll, gripper). A mismatch in the sixth entry is the
  gripper. Leave the arm disabled if a motor reports a fault or out-of-range feedback.
  Run `.venv/bin/python -m autotune.robot.robot` to check the station without requesting motion.
  Confirm that the stand feed shows the table at the calibrated resolution and the wrist
  feed shows the jaws. Device indices can change after reconnecting.
- **Profile offsets.** Elbow −0.19 rad: the team calibration's midpoint convention makes the
  folded rest pose a self-collision in RUA's model. RUA 0.1.11 uses encoder center 2,047.
  With the gripper offset of 0.734777 rad, a zero-radian command would send 1,568 ticks.
  `closed_position_radians` adds two ticks, giving a full-close target of 1,570,
  one tick above the servo minimum. The commandable span is about 0.0675–65.9142%
  of the measured 1,569–3,051 travel. Earlier exports used 156–3,044 or 1,572–3,013 and
  need their gripper state and action percentages converted before mixing with new data.
  `force_fraction` 0.3: RUA's default 0.1 suits a soft gripper; the rigid one drops blocks.
- **One owner of the serial port.** Stop the station before running LeRobot scripts
  (teleoperation, `rollout_molmo.py`, `set_gains`), and re-run `set_gains` afterwards.

## Run a goal with Astra or the VLA

`autotune/` is organised by role; each folder has a short README.

```
autotune/
  robot/      the body: station/ (RUA bring-up), sensing/ (stand camera, calibration, FK),
              recording/ (recorder, run log), units.py, robot.py (Robot)
  policies/   who acts: controller.py (protocol), vlm/ (Astra), vla/ (MolmoAct2)
  judging/    verifier: did the sub-goal succeed?
  learning/   data/ (runs → LeRobot shards), serve/ and train/ (Oscar)
  loop/       VLA-first improvement loop
  config/     robot.toml, vla.toml, loop.toml
  deploy/     laptop/ entry points, oscar/ job scripts
  calibration/stand/   stand-camera calibration;  licenses/   vendored-code licences
```

`Robot` owns bring-up checks, observations (both cameras + joints + gripper on one clock), a
fully recorded session, and safe parking; `autotune.loop.attempt` runs a bounded, verified attempt with any controller. Two controllers:

- **Astra** (`gpt-6.2-astra`) writes code against RUA's tools, with `locate` (pixel → robot
  frame from the calibrated stand camera) and a required `subgoal` label on every sequence.
  Needs `OPENAI_API_KEY` in the shell or `config.env`.
- **VLA** (MolmoAct2) streams action chunks through RUA's `stream_joints`. Server settings and
  safety limits are in `autotune/config/vla.toml`; `VLA_ENDPOINT` / `VLA_DEPLOYMENT` switch checkpoints.

```bash
bash autotune/deploy/laptop/station.sh start
.venv/bin/python -m autotune.deploy.laptop.run_robot --controller astra "Pick up the purple block and put it on the green plate."
.venv/bin/python -m autotune.deploy.laptop.run_robot --controller vla --max-seconds 20 "grasp the purple block"
.venv/bin/python -m autotune.deploy.laptop.run_robot --controller vla,astra "grasp the purple block"   # VLA first, Astra takes over
.venv/bin/python -m autotune.deploy.laptop.run_robot --controller vla --dry-run "grasp the purple block" # streams nothing
```

The [hybrid loop](../autotune/loop/README.md) checks Molmo every 3 seconds of active control
for up to 15 seconds per subgoal. Astra then has one continuous session of up to 180 seconds.
It declares its intent before each sequence and uses fresh observations to make corrections.
After each window or demonstration, Astra checks the subgoal and the whole task together.
Verified task completion ends the loop even when the subgoal failed. After the session, the default
[full-video reviewer](../autotune/judging/README.md) sends both camera views to Astra
and selects clips under the exact subgoal given to Molmo. The exporter saves them in
`data/autotune/shards/<run>-cycleNNN/`. Use `--no-process` to skip training reviews
and export, or `--no-video-review` to use the earlier sequence reviewer.
Use `--until-done` to return control to Molmo for the next subgoal.

```bash
.venv/bin/python -m autotune.deploy.laptop.run_cycle "Put the red tape in the clear bin." --dry-run   # no motion
.venv/bin/python -m autotune.deploy.laptop.run_cycle "Put the red tape in the clear bin."
.venv/bin/python -m autotune.deploy.laptop.run_cycle "Put the red tape in the clear bin." --subgoal "grasp the red tape"
```

Every run lands in `data/autotune/runs/<time>-<goal>/` (video frames, 50 Hz joints, state, every action
with its controller, sub-goal and time span, Astra's reasoning, VLA chunks, and a verified
outcome per attempt in `attempts.jsonl`). Turning runs into training data:

| Step | Command |
| --- | --- |
| Clean (drop holds, 30 Hz) and label sub-goal segments | `.venv/bin/python -m autotune.deploy.laptop.process_run RUN [RUN…]` |
| … plus an episode preview video | add `--preview` |
| … plus a LeRobot dataset (MolmoAct2 format + `train_norm.json`) in `data/autotune/shards/NAME` | add `--export NAME [--only-success] [--controllers astra,vla]` (default astra; resets never exported) |
| Check / redo the stand-camera calibration | `.venv/bin/python -m autotune.robot.sensing.stand_calibration check` · `collect` (moves the arm; red tape on the fixed jaw's tip) |
