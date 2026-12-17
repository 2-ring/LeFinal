# Six-task evaluation

Use `python experiments/benchmark/summarize.py --figure figure1.svg` from the
code root. The script prints the three tables and writes a grouped bar chart.
It uses the per-task percentages in Tables 1 and 3 and the layouts in Table 2.
The two additional controls have only overall percentages in sections 4.2 and
4.3. The script reports those separately. No trial logs are embedded.

For each method, average tasks 1–2 for seen success and tasks 3–6 for unseen
success. Average all six task rates for overall success. Give each task equal
weight. These labels refer to FT-3 scene layouts, independent of any episode
split used during fine-tuning.

## Score new trials

Use a separate CSV with a header of `method,task,trial,success`. Additional
columns such as checkpoint hash, instruction, run ID and elapsed seconds are
allowed. Use one record for each physical attempt. The accepted names are

- `Base`, `FT-1`, `FT-2`, `FT-3`
- `Direct Astra`, `Corrective prompts`
- `Harness`, `Human FT + harness`, `Astra FT + harness`

For each method tested, supply task IDs 1 through 6 with trial numbers 1 through
5 per task. A successful placement scores 1 and failure scores 0. A grasp or lift
alone is insufficient. The scorer rejects incomplete groups and duplicate trials.

```bash
python experiments/benchmark/summarize.py --trials "$TRIALS"
```

Add `--figure independent.svg` if all four Table 1 methods are present.
The program uses only the supplied trials in this mode.

## Physical setup

Use the same camera and arm frame for all methods. Restore the layout before
each attempt. For the distractor task, record which object the instruction
names. Fix and log the time budget, controller configuration and reset procedure
before comparison. The paper specifies relative placements, but gives no exact
coordinates or per-trial time series. Its speed comparison is qualitative.

The [baseline runner](../../scripts/rollout_molmo.py) uses a supervised
LeRobot session. The following flags identify the experiment. Physical runs
require calibrated hardware, a compatible server, and a clear workspace.
The direct and coaching conditions require Astra access. Do not issue live
commands in an offline test environment.

| Method | Runner arguments and control |
| --- | --- |
| Base, FT-1, FT-2, FT-3 | `--no-handoff --task "$TASK"` with the corresponding served checkpoint |
| Direct Astra | `--astra-only --task "$TASK"` starts the joint controller at the first interactive start. The runner initializes the LeRobot inference client but disables policy switching. |
| Corrective prompts | `--coach without-demo --task "$TASK"` against the base server. Use `/stuck` at a stall to ask for a correction. |
| Harness | [run_robot.py](../../autotune/deploy/laptop/run_robot.py) with `--controller astra "$TASK"` |
| Both combined methods | [run_cycle.py](../../autotune/deploy/laptop/run_cycle.py) with `"$TASK" --until-done --no-process`. Change the served checkpoint between the human and Astra conditions. |

For baseline clients set `MOLMO_ENDPOINT` and `MOLMO_DEPLOYMENT`. For the
hybrid loop use `VLA_ENDPOINT` and `VLA_DEPLOYMENT`. Set `OPENAI_API_KEY`
in the environment for Astra. Model requests may transmit camera images and
incur charges. The [example settings](../../config.example.env) show the
machine-specific fields. Never reuse another arm's calibration for motion.

The live harness source uses the RUA station contract from data collection.
Current RUA releases changed this interface. Live use requires adapting and
revalidating the station integration. The offline tests use stand-ins for the
robot and model calls. They do not certify physical operation.
