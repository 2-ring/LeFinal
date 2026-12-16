# autotune: a frontier VLM teaching a VLA on a real robot

## The idea

A frontier vision-language model (**Astra**, gpt-6.2-astra) can already make a robot arm do
new tasks by reasoning and writing motion code. It works zero-shot, but it is slow (seconds
per decision) and expensive. A vision-language-action model (**MolmoAct2**) is fast and cheap
to run, but it can't do tasks it wasn't trained on.

**autotune connects the two:**
- the VLA tries each step of a task;
- when it fails, Astra does that step itself;
- Astra's successful attempts are recorded, cleaned, labelled and used to fine-tune the VLA
  in the background;
- next time, the improved VLA tries first.

Over time the VLA takes over more of the work and Astra is needed less. The system teaches
itself new tasks in whatever setup it's placed in, and the training data lands exactly where
the VLA is weak.

## Why it's worth it

- **Only the VLA is fine-tuned.** Astra is never trained. It stays a general, zero-shot model
  and is called only where it's needed:
  - to propose sub-goals and judge outcomes;
  - to demonstrate a sub-goal when the VLA fails it.
- **So the deployed system is as capable as the VLM from day one.** Any sub-goal Astra can do
  zero-shot, autotune can do, with no task-specific data collection beforehand.
- **It gets cheaper and faster the longer it runs.** Every sub-goal the VLA learns moves from
  the expensive path to the cheap one:
  - Astra costs seconds per decision and cents per call;
  - MolmoAct2 costs about 0.3 s per action chunk and is almost free to run.
- **The expected curve after deployment:** the average cost and time per sub-goal fall
  steadily, while coverage never drops below the VLM's, because Astra is always the fallback.
  Two headline measurements:
  - the share of sub-goals the VLA handles over time;
  - Astra cost per sub-goal over time.

## The core loop: sub-goal iteration

The **sub-goal** is the basic unit of action, data and measurement.

```
task ("put the red tape in the clear bin")
 └─ for each sub-goal Astra proposes ("move above the tape", "grasp the tape", "place it in the bin"):
     1. SNAPSHOT  arm pose + object positions (calibrated stand camera)
     2. VLA       MolmoAct2 acts for up to 15 seconds, in 3-second windows
     3. JUDGE     Astra checks the camera views after each window
     4. success → next sub-goal
        failure → Astra controls the arm for up to 180 seconds in one conversation
     5. verify the final sub-goal before advancing
     6. export after background sequence reviews → fine-tune on Oscar → serve the new checkpoint
```

**Design choices behind it:**
- **One VLA attempt per sub-goal, then intervene.** Retrying a policy from the same state
  mostly reproduces the failure.
- **Astra continues from wherever the VLA left the scene.** The resulting demos are
  failure-recovery data. Whether that data is more valuable than clean demos is the team's
  original research question, here with the human expert automated.
- **Fine-tuning runs in the background, in batches,** always mixing older data back in so the
  VLA doesn't forget. A new checkpoint is promoted only if it is no worse on held-out data.

## How Astra controls the robot

We adopted the best existing approach rather than building one. Several sources agree that
frontier models do far better as **coding agents issuing absolute Cartesian moves**, with
feedback after every move, than when outputting joint deltas or picking from named skills.
Those sources are Robocurve, JustRUA, and Anthropic's robotics experiments.

**Hebbian RUA** provides this for the SO-101:
- a station server that owns the motors and cameras;
- inverse kinematics;
- safety checks on every command;
- tools designed for LLMs.

On top of that, a calibrated stand camera gives Astra a `locate` tool: point at a pixel and
get back the robot-frame position. This resolves the depth ambiguity of a single camera.

## Turning robot runs into training data

- **Record everything on one clock:** both cameras, joints, gripper, commands, and every Astra
  turn with its reasoning and tool calls.
- **Clean deterministically:** drop the holds where the arm sits still while Astra thinks,
  resample to 30 Hz, and pair each frame with the *commanded* action. Nothing is smoothed or
  invented.
- **Segment and label.** Astra declares its intent before every sequence. A separate verifier
  reviews recorded views in the background. The control loop waits for a final subgoal verdict.
  After a successful demonstration, training keeps the continuous sequence leading
  to completion. Earlier episodes need evidence of object progress at the cut.
  The [filter](learning/data/README.md) excludes later cleanup and
  flags uncertain intents for review.
- **Export** in the team's MolmoAct2 LeRobot format, so the team's fine-tuning pipeline reads
  it directly.

## The wider vision: open-ended self-improvement

Once the loop works, the same machinery scales toward a robot that improves itself in its
environment with minimal human help.
- **Task proposal at the frontier:** with many objects in the workspace, Astra proposes tasks
  the VLA *can't yet* do, guided by per-sub-goal success rates. This is like Voyager's
  automatic curriculum or SOAR's VLM-proposed tasks, but with the VLM also demonstrating.
- **Self-resetting:** tasks that rearrange objects keep the scene usable, and a "tidy"
  behaviour brings things back into reach. When it truly needs a person, it asks once, with
  all requests batched. **Interventions per hour** is a headline metric.
- **Two speeds of learning:**
  - *fast:* Astra keeps a memory of tips and reusable skills, like Voyager's skill library;
  - *slow:* the VLA's weights improve through fine-tuning, like RoboCat's self-generated data.
- **An honest referee:** the team's fixed seen/unseen benchmark, re-run each training cycle,
  so the system can't fool itself with easy tasks or lenient grading.

## Philosophy

- **General system, not task tuning.** Nothing is specialised to one object or one task.
- **Adopt the best existing work, then improve it:**
  - RUA for the harness;
  - LeRobot and MolmoAct2 for the VLA;
  - the team's dataset format and training pipeline.
- **Honest data:**
  - the raw recording is never edited;
  - every derived file can be regenerated;
  - labels come from where the decision was actually made.
- **Full provenance:** every checkpoint traces back to the runs that produced it.

## Demo

`demo_video.mp4` shows one task, "put the red tape in the clear bin", split into sub-goals.
MolmoAct2 attempts each sub-goal first, and Astra takes over where it fails. Each panel shows
the stand camera next to the wrist camera.

## Layout and how to run

```
autotune/
  robot/      the body: RUA station setup, sensing (calibration, locate), recording
  policies/   who acts: vlm/ (Astra harness), vla/ (MolmoAct2 client, safety, streaming)
  judging/    did it work: VLM verifier (+ logged geometric measurements)
  learning/   data/ (clean, label, export), train/ and serve/ (Oscar)
  loop/       the sub-goal cycle: propose, snapshot, attempt, demo
  config/     robot.toml, vla.toml, loop.toml, train.toml
  deploy/     laptop/ and oscar/ entry points
data/autotune/   (gitignored) runs/, shards/
```

```bash
bash autotune/deploy/laptop/station.sh start          # RUA station (arm + cameras)
OSCAR_LOGIN=oscar-campus bash scripts/oscar/start.sh  # MolmoAct2 server on Oscar
.venv/bin/python -m autotune.deploy.laptop.run_cycle "Put the red tape in the clear bin." --until-done
.venv/bin/python -m autotune.deploy.laptop.train submit   # background fine-tune on the exported shards
```
