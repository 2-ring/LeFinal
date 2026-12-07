# judging/ — did it work?

verifier.py: verify(subgoal, before_images, after_images, robot_result) → Verdict(success, evidence, scene_effect, source), a vision-language judge (gpt-6.2-astra) with optional physical checks. geometry.py: measurable checks for vocabulary sub-goals ("above X", "grasp X", "lift X", "place X on/in Y", "place X at (x, y)") from located objects, the tool pose and commanded-vs-measured gripper; `combine` lets geometry decide where it is defined and the VLM elsewhere.

Runs on the laptop (the VLM calls OpenAI). Used live by loop.attempt / loop.cycle and offline by learning/data/label.
