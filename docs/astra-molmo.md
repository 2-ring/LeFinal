# How Astra and Molmo control the SO-101 arm

Astra gives Molmo one step (a **subgoal**) at a time — move above an object, grasp it, lift it or place it.

## When Astra takes over

- **Molmo tries first.** It plans 30 moves and executes up to 15 in half a second before planning again.
- **Every 3 seconds of control**, the arm pauses. After 0.3 seconds, Astra compares before-and-after images from both cameras and reads the robot’s report. Success ends the step.
- **After 5 unsuccessful checks (15 seconds)**, Astra takes over where Molmo stopped. It can step in sooner if Molmo reports an error or refuses to move. A robot fault stops the task.
- **Astra has 3 minutes** to finish the step. A separate check confirms success.

Each task lasts up to 8 rounds. If a step fails twice in a row, Astra picks another step or stops.

## How Astra moves the arm

The **harness** checks and carries out Astra’s instructions. Astra reviews fresh images after each move.

| Skill | How it works |
|---|---|
| Find | Astra marks the object’s top in the fixed camera view. The camera angle and object height help estimate its position. |
| Line up | Wrist camera arrows show where the fingers close. The fixed camera shows their height. |
| Check reach | The harness blocks moves likely to miss the target or approach at the wrong angle. |
| Pick up | Close the fingers, lift 1–6 cm and wait 0.5 seconds. Check both views for slipping. |
| Place | Release the object over the target and raise the hand straight up. |

## Which frames train Molmo?

- **Only Astra’s movements.** Trim pauses, keep about 0.15 seconds on each side of a move and drop clips shorter than 0.3 seconds.
- **Astra reviews both videos** and selects useful motion. It can keep a good lift even if placement fails. It excludes failed moves, cleanup and human help.
- **Each frame keeps Molmo’s original instruction.** At 30 frames per second, the software pairs both images and the arm and finger positions with the next command (33 milliseconds later).
