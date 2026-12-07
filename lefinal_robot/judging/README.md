# judging/ — did it work?

verify(subgoal, before_images, after_images, robot_result) → Verdict(success, evidence, scene_effect), a vision-language judge (gpt-6.2-astra) with optional physical checks whose findings are added as evidence.

Runs on the laptop, calls OpenAI. Used live by Robot.attempt and offline by learning/data/label.
