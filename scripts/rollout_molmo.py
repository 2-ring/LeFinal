"""Run a supervised MolmoAct2 rollout through the local Oscar SSH forward."""

import argparse
import csv
import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from threading import Event, Lock
from unittest.mock import patch

import cv2
from lerobot.cameras import CameraConfig
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.inference import RemoteInferenceConfig
from lerobot.robots.so_follower import SO101FollowerConfig
from lerobot.rollout import InteractiveSession, RolloutConfig
from lerobot.rollout.configs import BaseStrategyConfig, RolloutStrategyConfig
from lerobot.rollout.strategies.base import BaseStrategy
from lerobot.rollout.strategies.core import send_next_action
from lerobot.scripts.lerobot_rollout import rollout

import astra_coach
from astra_control import AstraControl
from camera_preview import configured_cameras, live_views, open_camera_viewer
from setup_config import ROOT, read_value
from gripper_feedback import GripperFeedback
from molmo_prompt import prompt_budget
from molmo_preview import record_policy_views
from rollout_recording import RolloutRecording


RECOVERY_CHUNKS = 12
_joint_only = ContextVar("molmo_joint_only", default=False)


@CameraConfig.register_subclass("molmo_opencv")
@dataclass
class MolmoCameraConfig(OpenCVCameraConfig):
    """Width and height describe the physical USB capture mode."""


def policy_image(rgb):
    """Resize the entire view to the 224-pixel square expected by this checkpoint."""
    return cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)


class MolmoCamera(OpenCVCamera):
    @property
    def use_rgb(self):
        # SOFollower checks this flag when assembling an observation. Scope it
        # to the calling thread so the preview and camera capture stay live.
        return not _joint_only.get()

    def peek_for_coaching(self):
        try:
            return super().read_latest()
        except TimeoutError:
            return None

    def read_latest(self, max_age_ms=500):
        # Opening the other USB camera can briefly interrupt this stream.
        # Allow startup to settle while still requiring a fresh observation.
        deadline = time.monotonic() + (3.0 if self._first_observation else 0.25)
        while True:
            try:
                frame = super().read_latest(max_age_ms=max_age_ms)
                self._first_observation = False
                return frame
            except TimeoutError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(0.01, remaining))

    def _reset_connection_settings(self):
        super()._reset_connection_settings()
        self._first_observation = True
        if self.capture_width is None or self.capture_height is None:
            raise ValueError("Set native camera width and height in config.env")
        # LeRobot advertises width/height to the policy. The USB device uses
        # capture_width/capture_height, which stay at its native resolution.
        self.width = self.height = 224

    def _postprocess_image(self, image):
        return policy_image(super()._postprocess_image(image))


def read_joint_observation(robot):
    token = _joint_only.set(True)
    try:
        return robot.get_observation()
    finally:
        _joint_only.reset(token)


@RolloutStrategyConfig.register_subclass("measure_joint_limits")
@dataclass
class MeasuredRolloutConfig(BaseStrategyConfig):
    """Record each successful command, optionally alternating inference and motion."""

    handoff: bool = False
    astra_only: bool = False
    sequential: bool = False
    demo_video: str | None = None
    coach: str | None = None
    gripper_feedback: str | None = None

    @property
    def initial_selection(self):
        return ("astra" if self.astra_only else "molmo", 0)


class HandoffSession(InteractiveSession):
    def __init__(self, strategy, ctx):
        super().__init__(strategy, ctx)
        self.strategy = strategy
        if ctx.runtime.cfg.strategy.astra_only:
            return
        self._commands["stuck"] = (self.flag_stall, "", "ask Astra for a corrective Molmo prompt")
        for name in ("astra", "molmo"):
            self._commands[name] = (self.select, "", f"give {name} direct control")

    def flag_stall(self, cmd):
        with self.strategy.stall_lock:
            if not self.controller.running or self.strategy.recording is None or self.strategy.selection[0] != "molmo":
                self._print("Use /stuck while Molmo is running.")
                return
            if not astra_coach.api_key():
                self._print("Astra requires OPENAI_API_KEY in config.env or the shell.")
                return
            if self.strategy.stall.is_set():
                self._print("A correction is already pending or in progress.")
                return
            self.strategy.recording.event("stuck")
            self.strategy.stall.set()
        self._print("Astra correction requested for the next chunk boundary.")

    def select(self, cmd):
        with self.strategy.stall_lock:
            if self.strategy.recording is None or not self.controller.running:
                self._print("Start a handoff run with /start first.")
                return
            if cmd.name == "astra" and not astra_coach.api_key():
                self._print("Astra requires OPENAI_API_KEY in config.env or the shell.")
                return
            owner, generation = self.strategy.selection
            if owner != cmd.name:
                self.strategy.stall.clear()
                self.strategy.selection = (cmd.name, generation + 1)
                self.strategy.recording.event("handoff_requested", controller=cmd.name, generation=generation + 1)
        self._print(f"Selected {cmd.name}.")


class CoachSession(InteractiveSession):
    def __init__(self, strategy, ctx):
        super().__init__(strategy, ctx)
        self.strategy = strategy
        self._commands["stuck"] = (self.flag_stall, "", "start recovery once at the next chunk boundary")
        for name, outcome in (("placed", "placement in the bin"), ("lift", "lift only"), ("miss", "miss")):
            self._commands[name] = (self.score, "", f"score {outcome} and end the session")

    def flag_stall(self, cmd):
        with self.strategy.stall_lock:
            recording = self.strategy.recording
            if self.controller.running and recording is not None and not self.strategy.stall.is_set():
                recording.event("stuck")
                self.strategy.stall.set()
                self._print("Stall flagged.")
            else:
                self._print("Use /stuck once during a running trial.")

    def score(self, cmd):
        folder = self.strategy.trial_folder
        if folder is None:
            self._print("Start a trial first.")
            return
        self.controller.stop()
        path = folder / "outcome.txt"
        if not path.exists():
            path.write_text(cmd.name + "\n")


class MeasuredRollout(BaseStrategy):
    def setup(self, ctx):
        self.selection = ctx.runtime.cfg.strategy.initial_selection
        self.astra = AstraControl()
        self.stall = Event()
        self.stall_lock = Lock()
        self.recording = None
        self.trial_folder = None
        self.reference = astra_coach.demo_frames(ctx.runtime.cfg.strategy.demo_video) if ctx.runtime.cfg.strategy.coach == "with-demo" else []
        self.preview = ExitStack()
        super().setup(ctx)
        cameras = ctx.hardware.robot_wrapper.cameras
        open_camera_viewer("Molmo SO-101 cameras", cameras)
        self.preview.enter_context(live_views({name: camera.read_latest for name, camera in cameras.items()}))

    def teardown(self, ctx):
        try:
            self.preview.close()
        finally:
            super().teardown(ctx)

    def run_handoff(self, ctx, folder, feedback, gripper_events):
        cfg = ctx.runtime.cfg
        stop = ctx.runtime.shutdown_event
        robot = ctx.hardware.robot_wrapper
        engine = ctx.policy.inference
        deadline = time.monotonic() + cfg.duration if cfg.duration else math.inf

        def running():
            if engine.failed:
                raise RuntimeError(engine.failure_traceback)
            return not stop.is_set() and time.monotonic() < deadline

        while running():
            selection = self.selection

            def active():
                return self.selection == selection and running()

            def dispatch(send):
                with self.stall_lock:
                    if not active():
                        return False
                    send()
                    return True

            engine.pause()
            self._require_interpolator().reset()
            pose = read_joint_observation(robot)
            if not dispatch(lambda: robot.send_action({k: pose[k] for k in ctx.data.ordered_action_keys})):
                continue
            owner, generation = selection
            self.recording.event("controller_active", controller=owner, generation=generation)
            print(f"Control: {owner}", flush=True)
            if owner == "astra":
                self.astra.run(robot, engine, read_joint_observation, active, dispatch, stop, cfg.fps,
                               self.recording.event)
            else:
                self.handoff_instruction = None
                self.run_sequential(ctx, folder, feedback, gripper_events, active=active, dispatch=dispatch)
                if self.handoff_instruction:
                    decorated, goal = self.handoff_instruction
                    if decorated != goal and engine.task == decorated:
                        engine.set_task(goal)

    def run_sequential(self, ctx, folder, feedback, gripper_events, *, active=None, dispatch=None):
        engine = ctx.policy.inference
        robot = ctx.hardware.robot_wrapper
        cfg = ctx.runtime.cfg
        stop = ctx.runtime.shutdown_event
        deadline = time.monotonic() + cfg.duration
        interpolator = self._require_interpolator()
        if cfg.interpolation_multiplier != 1 or engine.config.chunk_merge != "aligned":
            raise ValueError("Sequential playback requires aligned chunks and one tick per action")

        def running():
            if active is not None:
                return active()
            if engine.failed:
                raise RuntimeError(engine.failure_traceback)
            return not stop.is_set() and time.monotonic() < deadline

        coaching = cfg.strategy.coach is not None or active is not None
        frames = astra_coach.AttemptFrames()
        goal = engine.task
        instruction = goal
        subgoal = None
        remaining = None
        awaiting_first_action = False
        while running():
            # Arrest any remaining motion at the measured pose before taking the
            # camera snapshot. The driver's ordinary hold repeats its last target.
            pose = read_joint_observation(robot)
            if not running():
                return
            robot.send_action({key: pose[key] for key in ctx.data.ordered_action_keys})
            if engine.task != instruction:
                # An operator can replace the active goal with /subtask.
                goal = engine.task
                subgoal = None
            if self.stall.is_set() and remaining is None:
                if coaching:
                    print("HOLD  | asking Astra for one correction", flush=True)
                    paused = time.monotonic()
                    current = frames.at_stall(paused, robot.cameras)
                    recent = [(t - paused, kind, value) for t, kind, value in gripper_events
                              if 0 <= paused - t <= astra_coach.HISTORY_SECONDS]
                    correction_dir = folder
                    if active is not None:
                        correction_dir = folder / f"correction-{time.monotonic_ns()}"
                        correction_dir.mkdir()
                    task_at_pause = engine.task
                    worker = ThreadPoolExecutor(max_workers=1)
                    try:
                        reply = worker.submit(astra_coach.request_correction, current, self.reference,
                                              correction_dir, self.recording.event, goal=goal, gripper=recent)
                        while not reply.done():
                            if stop.is_set() or (active is not None and not active()):
                                return
                            stop.wait(0.02)
                        if stop.is_set() or (active is not None and not active()):
                            return
                        if engine.task != task_at_pause:
                            self.stall.clear()
                            continue
                        subgoal = reply.result()
                    finally:
                        worker.shutdown(wait=False, cancel_futures=True)
                    print(f"Astra subgoal: {subgoal}", flush=True)
                    awaiting_first_action = True
                remaining = RECOVERY_CHUNKS
                deadline = time.monotonic() + cfg.duration
            engine.resume()
            # pause() discards the old queue. Wait for Oscar to acknowledge the
            # invalidation before publishing this cycle's only observation.
            while running() and engine.runtime.held:
                stop.wait(0.005)
            if not running():
                return
            obs = robot.get_observation()
            instruction = f"Current subgoal: {subgoal}" if subgoal else goal
            if feedback is not None:
                instruction = feedback.instruction(instruction)
            if instruction != engine.task and not engine.set_task(instruction):
                raise ValueError("Molmo rejected the rollout instruction")
            # LeRobot builds a complete observation for local dispatch. Reuse
            # this chunk's images and refresh the joint measurements each tick.
            chunk_images = {name: obs[name] for name in robot.cameras}
            if active is not None:
                self.handoff_instruction = (instruction, goal)
            engine.notify_observation(ctx.processors.robot_observation_processor(obs))
            # Aligned scheduling accepts a given capture only once. Withhold the
            # next snapshot until playback is finished and the arm is held again.
            while running() and not engine.dispatch_allowed():
                if coaching and remaining is None:
                    frames.observe(time.monotonic(), robot.cameras)
                stop.wait(0.005)
            if not running():
                return
            steps = min(16, engine.runtime.queue.qsize())
            for _ in range(steps):
                tick = time.monotonic()
                obs = {**chunk_images, **read_joint_observation(robot)}
                if not running():
                    return
                if coaching and remaining is None:
                    frames.observe(tick, robot.cameras)
                processed = ctx.processors.robot_observation_processor(obs)

                def send_tick():
                    if send_next_action(processed, obs, ctx, interpolator) is None:
                        raise RuntimeError("Sequential playback interrupted at the dispatch gate")

                if dispatch is None:
                    send_tick()
                elif not dispatch(send_tick):
                    return
                if awaiting_first_action:
                    self.recording.event("first_subgoal_action_sent")
                    awaiting_first_action = False
                stop.wait(max(0, tick + 1 / cfg.fps - time.monotonic()))
            engine.pause()
            interpolator.reset()
            if remaining is not None:
                remaining -= 1
                if not remaining:
                    if active is not None:
                        subgoal = remaining = None
                        self.stall.clear()
                        continue
                    print("Recovery budget reached. Score the trial with /placed, /lift (lift only), or /miss.", flush=True)
                    return

    def run(self, ctx):
        robot = ctx.hardware.robot_wrapper
        observe, send = robot.get_observation, robot.send_action
        joints = tuple(robot.action_features)
        rows = []
        clipped = dict.fromkeys(joints, 0)
        trimmed = dict.fromkeys(joints, 0.0)
        any_arm_clipped = 0
        measured = {}
        folder = ROOT / "data" / "live_red_object" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder.mkdir(parents=True)
        recording = RolloutRecording(folder, ctx.runtime.cfg.fps)
        coach = ctx.runtime.cfg.strategy.coach
        mode = ctx.runtime.cfg.strategy.gripper_feedback
        feedback = GripperFeedback(mode) if mode else None
        handoff = ctx.runtime.cfg.strategy.handoff
        if coach or feedback or handoff:
            self.trial_folder = folder
            trial = dict(condition=coach or f"molmo-{mode}", task=ctx.policy.inference.task,
                         gripper_feedback=mode, recovery_chunks=RECOVERY_CHUNKS)
            if handoff:
                trial = dict(condition="direct-astra" if ctx.runtime.cfg.strategy.astra_only else "handoff",
                             task=ctx.policy.inference.task, model=astra_coach.MODEL,
                             gripper_feedback=mode, duration_s=ctx.runtime.cfg.duration or None)
            if coach:
                trial.update(model=astra_coach.MODEL, corrected_chunks=RECOVERY_CHUNKS)
            (folder / "trial.json").write_text(json.dumps(trial))
        initial_task = ctx.policy.inference.task if coach or feedback else None

        gripper_events = deque(maxlen=256)  # Two events per 30 Hz tick, plus boundary observations.

        def read_positions():
            observation = observe()
            if coach or handoff:
                gripper_events.append((time.monotonic(), "measured", observation["gripper.pos"]))
            measured.update((joint, observation[joint]) for joint in joints)
            return observation

        def record_command(requested):
            nonlocal any_arm_clipped
            applied = send(requested)
            if (coach or handoff) and "gripper.pos" in applied:
                gripper_events.append((time.monotonic(), "target", applied["gripper.pos"]))
            limited = [j for j in joints if abs(requested[j] - applied[j]) > 1e-4]
            any_arm_clipped += any(j != "gripper.pos" for j in limited)
            for joint in limited:
                clipped[joint] += 1
                trimmed[joint] += abs(requested[joint] - applied[joint])
            rows.append([time.perf_counter() - recording.start] + [
                value for j in joints for value in (measured.get(j), requested[j], applied[j])
            ])
            return applied

        try:
            with (
                recording.video(robot.cameras, ctx.runtime.shutdown_event),
                record_policy_views(ctx.policy.inference.client, folder, recording, initial_task if coach else None,
                                    check_budget=bool(coach or feedback)),
                feedback.record(robot.inner, folder, recording.start) if feedback else nullcontext(),
                patch.object(robot, "get_observation", read_positions),
                patch.object(robot, "send_action", record_command),
            ):
                with self.stall_lock:
                    self.stall.clear()
                    self.selection = ctx.runtime.cfg.strategy.initial_selection
                    self.recording = recording
                try:
                    if handoff:
                        try:
                            self.run_handoff(ctx, folder, feedback, gripper_events)
                        finally:
                            pose = read_joint_observation(robot)
                            robot.send_action({k: pose[k] for k in ctx.data.ordered_action_keys})
                    elif ctx.runtime.cfg.strategy.sequential:
                        self.run_sequential(ctx, folder, feedback, gripper_events)
                    else:
                        super().run(ctx)
                finally:
                    with self.stall_lock:
                        self.recording = None
        finally:
            if coach or feedback:
                ctx.policy.inference.pause()
                if ctx.policy.inference.task != initial_task:
                    ctx.policy.inference.set_task(initial_task)
                self.stall.clear()
            with (folder / "joint_targets.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["time_s"] + [
                    f"{j}.{field}" for j in joints for field in ("measured", "requested", "sent")
                ])
                writer.writerows(rows)
            print(f"Driver altered an arm joint target on {any_arm_clipped}/{len(rows)} commands.", flush=True)
            for joint in joints:
                if clipped[joint]:
                    unit = "gripper percentage points" if joint == "gripper.pos" else "degrees"
                    print(f"{joint}: {clipped[joint] / len(rows):.1%} of commands clipped, "
                          f"mean {trimmed[joint] / clipped[joint]:.2f} {unit} removed when clipped.")
            print(f"Joint trace saved to {folder / 'joint_targets.csv'}", flush=True)


DEFAULT_TASK = "Pick up the red roll of tape."


def rollout_config(task=DEFAULT_TASK, *, step500=False, step250=False, handoff=False, astra_only=False, duration=None, sequential=False, coach=None, gripper_feedback=None, demo_video=None):
    settings = (ROOT / "config.env").read_text()
    cameras = {}
    for name, specification in configured_cameras(settings).items():
        if specification.pop("type") != "opencv":
            raise ValueError(f"Expected an OpenCV camera for {name}")
        cameras[name] = MolmoCameraConfig(**specification)
    if set(cameras) != {"stand", "wrist"}:
        raise ValueError("Set both stand and wrist cameras in config.env")
    port, deployment = 17448, "lefinal-so101"
    if step250:
        port, deployment = 17450, "lefinal-so101-step250"
    elif step500:
        port, deployment = 17449, "lefinal-so101-step500"
    return RolloutConfig(
        strategy=MeasuredRolloutConfig(handoff=handoff, astra_only=astra_only,
                                       sequential=handoff or sequential or bool(coach or gripper_feedback),
                                       coach=coach, gripper_feedback=gripper_feedback, demo_video=demo_video),
        robot=SO101FollowerConfig(
            port=read_value(settings, "FOLLOWER_PORT"),
            id=read_value(settings, "FOLLOWER_ID"),
            calibration_dir=ROOT / "calibration" / "follower",
            use_degrees=True,
            max_relative_target=None,
            cameras=cameras,
        ),
        inference=RemoteInferenceConfig(
            endpoint=os.environ.get("MOLMO_ENDPOINT", f"tcp/127.0.0.1:{port}"),
            deployment=os.environ.get("MOLMO_DEPLOYMENT", deployment),
            semantics="so101-degrees-gripper-percent-v1",
            encoding="jpeg",
        ),
        rename_map={
            "observation.images.stand": "observation.images.cam0",
            "observation.images.wrist": "observation.images.cam1",
        },
        task=task,
        fps=30,
        duration=duration if duration is not None else (0 if handoff else 30),
        interactive=True,
        return_to_initial_position=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable direct /astra and /molmo control (default for ordinary rollouts)")
    parser.add_argument("--astra-only", action="store_true", help="Start with direct Astra joint control and disable switching")
    parser.add_argument("--duration", type=float, help="Wall-clock seconds (default: 30, or operator-ended with explicit --handoff)")
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--step250", action="store_true", help="Use the 25-demo step 250 checkpoint")
    checkpoints.add_argument("--step500", action="store_true", help="Use the setup-2 step 500 checkpoint")
    parser.add_argument("--task", help="Override the default rollout or coaching task")
    parser.add_argument("--sequential", action="store_true", help="Hold for inference, then play up to 16 actions")
    parser.add_argument("--gripper-feedback", choices=["current", "position", "off"], default="off",
                        help="Gripper readings in every Molmo request (default: off)")
    parser.add_argument("--coach", choices=["with-demo", "without-demo", "off"], default="off",
                        help="Astra coaching on /stuck (default: off)")
    parser.add_argument("--demo-video", help="1920 × 1080 pickup reference video for --coach with-demo")
    args = parser.parse_args()
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be a finite positive number")
    if args.astra_only:
        if args.handoff is not None or args.coach != "off" or args.gripper_feedback != "off":
            parser.error("--astra-only cannot be combined with handoff, coaching or gripper feedback")
        if not astra_coach.api_key():
            parser.error("--astra-only requires OPENAI_API_KEY")
    if args.handoff and args.coach != "off":
        parser.error("Choose --handoff for direct control or --coach for the /stuck recovery experiment")
    if args.handoff and not astra_coach.api_key():
        parser.error("--handoff requires OPENAI_API_KEY in config.env or the shell")
    if args.task is None:
        args.task = DEFAULT_TASK if args.coach == "off" else astra_coach.TASK
        if args.step250 and args.coach == "off":
            args.task = "Pick up the red tape and place it in the clear plastic bin"
        if args.step500 and args.coach == "off":
            args.task = "Pick up the red tape roll and place it in the clear bin."
    if bool(args.demo_video) != (args.coach == "with-demo"):
        parser.error("--coach with-demo and --demo-video PATH must be supplied together")
    if not args.task.strip():
        parser.error("--task requires a nonempty instruction")
    coach = None if args.coach == "off" else args.coach
    feedback = None if args.gripper_feedback == "off" else args.gripper_feedback
    if coach and not astra_coach.api_key():
        parser.error("Astra coaching requires OPENAI_API_KEY in config.env or the shell; use --coach off for Molmo only")
    if coach == "with-demo" and args.task.strip() != astra_coach.TASK:
        parser.error("--coach with-demo requires the default task for the pickup reference")
    handoff = args.handoff if args.handoff is not None else not (coach or feedback)
    duration = 30 if args.duration is None and args.handoff is None else args.duration
    config = rollout_config(args.task.strip(), step500=args.step500, step250=args.step250, handoff=handoff, astra_only=args.astra_only, duration=duration, sequential=args.sequential, coach=coach, gripper_feedback=feedback, demo_video=args.demo_video)
    print(f"Task: {config.task}", flush=True)
    print(f"Molmo gripper feedback: {args.gripper_feedback} | Astra coaching: {args.coach}", flush=True)
    if coach:
        print("Type /stuck during a run to send stand and wrist views to Astra.", flush=True)
    if args.astra_only:
        print("Direct Astra control. Use /start to begin and /stop to end.", flush=True)
    elif handoff:
        print("Use /stuck for a corrective Molmo prompt, /astra or /molmo to switch control, /stop to end.", flush=True)
    duration_label = f"{config.duration}s" if config.duration else "operator-ended"
    print(f"Duration: {duration_label} | Max relative target: {config.robot.max_relative_target}", flush=True)
    if coach or feedback:
        prompt_budget()  # Load the pinned tokenizer before connecting the robot.
    with ExitStack() as stack:
        if handoff:
            stack.enter_context(patch("lerobot.scripts.lerobot_rollout.InteractiveSession", HandoffSession))
        elif coach or feedback:
            stack.enter_context(patch("lerobot.scripts.lerobot_rollout.InteractiveSession", CoachSession))
        rollout(config)
