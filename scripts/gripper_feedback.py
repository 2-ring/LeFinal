"""Collect synchronized SO-101 gripper feedback for Molmo recovery trials."""

import csv
import time
from collections import deque
from contextlib import contextmanager
from unittest.mock import patch

from molmo_prompt import LIMIT, prompt_budget


class GripperFeedback:
    def __init__(self, mode):
        self.mode = mode
        self.history = deque(maxlen=4)

    @contextmanager
    def record(self, robot, folder, start):
        # These hooks run inside ThreadSafeRobot's existing serial I/O lock.
        observe, send = robot.get_observation, robot.send_action
        target = None
        with (folder / "gripper_feedback.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_s", "target_open_pct", "measured_open_pct", "current_raw"])

            def observe_with_current():
                observation = observe()
                elapsed = time.perf_counter() - start
                if not self.history or elapsed - self.history[-1][0] >= 0.15:
                    current = robot.bus.read("Present_Current", "gripper", normalize=False)
                    sample = (elapsed, target, observation["gripper.pos"], current)
                    self.history.append(sample)
                    writer.writerow(sample)
                return observation

            def remember_target(action):
                nonlocal target
                applied = send(action)
                if "gripper.pos" in applied:
                    target = applied["gripper.pos"]
                return applied

            with patch.object(robot, "get_observation", observe_with_current), patch.object(robot, "send_action", remember_target):
                yield

    def instruction(self, goal):
        # Preserve the complete goal/subgoal and the newest sensor reading first.
        # Older samples are optional and stay in chronological order.
        columns = "target/open %" + (", current raw" if self.mode == "current" else "")
        rows = []
        for _, target, opening, current in self.history:
            requested = "?" if target is None else str(round(target))
            row = f"{requested}/{opening:.0f}"
            if self.mode == "current":
                row += f", {current}"
            rows.append(row)
        if not rows:
            raise ValueError("No gripper reading available for the Molmo request")
        budget = prompt_budget()
        for start in range(len(rows)):
            instruction = f"{goal}\nGripper ({columns}), oldest first: " + "; ".join(rows[start:])
            if budget.count(instruction) < LIMIT:
                return instruction
        # Keep the essential signal even if the full position/current row won't fit.
        latest = self.history[-1]
        reading = f"Gripper current (raw): {latest[3]}" if self.mode == "current" else f"Gripper open: {latest[2]:.0f}%"
        instruction = f"{goal}\n{reading}"
        if budget.count(instruction) >= LIMIT:
            raise ValueError("Goal and subgoal exceed Molmo's prompt budget with the latest gripper reading; shorten the instruction")
        return instruction
