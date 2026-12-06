"""Direct joint-space actions for supervised SO-101 handoffs."""
import base64
import json
import math
import time
from concurrent.futures import Future
from threading import Thread
from urllib.request import Request, urlopen

import cv2

import astra_coach

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIP = "gripper.pos"
MOVE_SECONDS = 0.5
HANDOFF_SETTLE_SECONDS = 0.020


def joint_limits(robot):
    bus = robot.inner.bus
    limits = {GRIP: (0, 100)}
    for name in ARM:
        cal = bus.calibration[name]
        # LeRobot degrees are centered on the calibrated range midpoint.
        span = (cal.range_max - cal.range_min) * 360 / (bus.resolution(bus.motors[name].model) - 1)
        if span <= 0:
            raise ValueError(f"Invalid calibration for {name}")
        limits[name + ".pos"] = (-span / 2, span / 2)
    return limits


def targets(action, pose, limits):
    if isinstance(action, dict) and set(action) == {"hold"} and action["hold"] is True:
        return None
    if not isinstance(action, dict) or set(action) != {*ARM, "gripper_open_pct"}:
        raise ValueError("Expected five arm deltas and one gripper opening")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in action.values()):
        raise ValueError("Invalid joint value")
    target = {name + ".pos": pose[name + ".pos"] + action[name] for name in ARM}
    target[GRIP] = action["gripper_open_pct"]
    for key, (low, high) in limits.items():
        if not low <= pose[key] <= high or not low <= target[key] <= high:
            raise ValueError(f"{key} outside calibrated range")
    return target


def request_action(goal, obs, pose, previous, limits):
    prompt = (
        f"Control a supervised SO-101. Task: {goal}\n"
        f"Measured joint positions: {pose}. Calibrated bounds: {limits}. "
        f"Previous executed action: {previous}. Inspect the current stand and wrist views. "
        f"Return one JSON object with keys {', '.join(ARM)} (signed changes from the measured "
        "angles in degrees) and gripper_open_pct (absolute opening, "
        "0 closed, 100 open). Use zero for stationary arm joints. "
        "For each arm joint, choose a delta such that its calibrated minimum <= measured "
        "position + delta <= its calibrated maximum. Reduce the step if needed. "
        "Keep gripper_open_pct within the calibrated bounds for gripper.pos. "
        'Return {"hold":true} only when the current observations show the task is complete. '
        "If completion is uncertain, choose a cautious next action toward the goal. "
        "Try gripping from around the red tape (wrap around instead of putting one of your grippers through the center of the tape)"
    )
    content = [{"type": "input_text", "text": prompt}]
    for name in astra_coach.VIEWS:
        jpeg = astra_coach.jpeg(cv2.cvtColor(obs[name], cv2.COLOR_RGB2BGR))
        content.extend([{"type": "input_text", "text": name},
                        {"type": "input_image", "image_url": "data:image/jpeg;base64," +
                         base64.b64encode(jpeg).decode("ascii")}])
    payload = {"model": astra_coach.MODEL, "store": False, "reasoning": {"effort": "low"},
               "input": [{"role": "user", "content": content}]}
    req = Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json", "Authorization": "Bearer " + astra_coach.api_key()})
    with urlopen(req, timeout=45) as response:
        data = json.load(response)
    if data.get("status") != "completed":
        raise ValueError("Incomplete Astra reply")
    parts = [p["text"] for item in data["output"] if item["type"] == "message"
             for p in item["content"] if p["type"] == "output_text"]
    return json.loads("".join(parts))


class AstraControl:
    def __init__(self):
        self.pending = None

    def run(self, robot, engine, read_pose, active, dispatch, stop, fps, event):
        limits = joint_limits(robot)
        previous = None
        stop.wait(HANDOFF_SETTLE_SECONDS)
        while active():
            # A revoked HTTP call can finish in the background. Only one request
            # may be outstanding, and its worker has no access to the robot.
            if self.pending is not None and not self.pending.done():
                stop.wait(0.01)
                continue
            obs = robot.get_observation()
            pose = {key: float(obs[key]) for key in limits}
            goal = engine.task
            future = Future()

            def fetch(future=future, goal=goal, obs=obs, pose=pose, previous=previous):
                try:
                    future.set_result(request_action(goal, obs, pose, previous, limits))
                except Exception as exc:
                    future.set_exception(exc)

            if not active():
                return
            event("astra_action_requested", pose=pose, goal=goal)
            self.pending = future
            Thread(target=fetch, name="astra-action", daemon=True).start()
            while active() and not future.done():
                stop.wait(0.01)
            if not active():
                return
            if engine.task != goal:
                continue
            try:
                action = future.result()
                targets(action, pose, limits)
                current = read_pose(robot)
                target = targets(action, current, limits)
            except Exception as exc:
                event("astra_action_rejected", reason=str(exc))
                print(f"Astra holding ({exc}). Use /molmo to take over.", flush=True)
                while active():
                    stop.wait(0.01)
                return
            event("astra_action", action=action)
            if target is None:
                print("Astra reports the task is complete. Holding position. Use /molmo to take over.", flush=True)
                while active() and engine.task == goal:
                    stop.wait(0.01)
                continue
            steps = math.ceil(MOVE_SECONDS * fps)
            for step in range(1, steps + 1):
                tick = time.monotonic()
                if not active() or engine.task != goal:
                    break
                read_pose(robot)  # Refresh the measurement recorded with this tick.
                command = {k: current[k] + (v - current[k]) * step / steps for k, v in target.items()}
                if not dispatch(lambda: robot.send_action(command)):
                    return
                stop.wait(max(0, tick + 1 / fps - time.monotonic()))
            if active():
                measured = read_pose(robot)
                dispatch(lambda: robot.send_action({k: measured[k] for k in limits}))
                previous = action
