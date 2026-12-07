# autotune

The SO-101 system: a body (robot/), policies that act through it (policies/), a judge (judging/),
and the learning side (learning/) that turns runs into training data and new checkpoints; loop/ will tie them together.

Runs on the laptop next to the robot, except learning/serve and learning/train (Oscar GPUs).

Entry points: `python -m autotune.deploy.laptop.run_robot`, `python -m autotune.deploy.laptop.process_run`, `bash autotune/deploy/laptop/station.sh`. Runtime data: data/autotune/.
