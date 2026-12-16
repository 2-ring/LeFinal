"""The SO-101 behind the RUA station: one object both controllers drive.

    async with Robot.connect() as robot:
        robot.require_ready(await robot.check())
        async with robot.session("task", controllers=["vla", "astra"]) as session:
            result = await autotune.loop.attempt(session, controller, "grasp the purple block", max_seconds=20)
        await robot.park()

Robot owns the station connection and the things every controller needs: health checks,
observations (cameras + joints + gripper on one clock, in RUA and LeRobot units), enabling,
the lease, a recorded session, and a safe park. It knows nothing about policies or judging;
loop.attempt combines them. Controllers act only through what the session gives them.
"""

from __future__ import annotations

import re
import sys
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import cv2
import numpy as np
from hebbian_rua import StationClient

from autotune.robot.sensing.camera_model import CameraModel
from autotune.paths import STAND_CALIBRATION, robot_config
from autotune.robot.recording.runlog import RunLog
from autotune.robot.units import JOINTS, Units

CAMERAS = tuple(robot_config()["cameras"])  # ("stand", "wrist"): cam0, cam1 for the policies


PARK_TOLERANCE_RAD = 0.06  # arm joints must be this close to RUA's rest pose before torque is released


class RobotNotReady(RuntimeError):
    pass


def startup_hint(detail: str) -> str:
    """Identify the mismatched motors in RUA's startup hold refusal."""
    match = re.search(r"measured=\[([-\d, ]+)\],\s*goals=\[([-\d, ]+)\]", detail)
    if not match or "goals differ" not in detail:
        return ""
    names = (*JOINTS, "gripper")
    measured, goals = (re.findall(r"-?\d+", group) for group in match.groups())
    if len(measured) != len(goals) or len(goals) != len(names):
        return ""
    mismatches = [f"{name} (motor {i})" for i, (name, m, g) in enumerate(zip(names, measured, goals), 1)
                  if m != g]
    return " — startup mismatch on " + ", ".join(mismatches) if mismatches else ""


def mode(arm_state) -> str:
    """'holding', 'disabled', 'moving', ... whatever enum or string RUA returns."""
    value = arm_state.mode
    return str(getattr(value, "value", value))


@dataclass
class Observation:
    t_ns: int                       # arm state sample time
    joints: np.ndarray              # (5,) RUA radians
    gripper: float                  # RUA opening, 0 closed .. 1 open
    images: dict[str, np.ndarray]   # camera -> BGR image
    image_t_ns: dict[str, int] = field(default_factory=dict)
    tool: tuple[float, float, float] | None = None  # RUA tool pose position (gripper_frame_link), metres

    def lerobot_state(self, units: Units) -> np.ndarray:
        """(6,) LeRobot midpoint degrees + gripper percent, as in the MolmoAct2 training data."""
        return units.to_lerobot(self.joints[None], np.array([self.gripper]))[0].astype(np.float32)


@dataclass
class Session:
    """What a controller gets for one run: the station, the lease, the arm name, the log."""
    robot: "Robot"
    lease: object
    log: RunLog
    outcome: dict = field(default_factory=dict)  # written to outcome.json when the session ends

    @property
    def station(self) -> StationClient:
        return self.robot.station

    @property
    def arm(self) -> str:
        return self.robot.arm


class Robot:
    def __init__(self, station: StationClient, arm: str, cameras: Sequence[str] = CAMERAS) -> None:
        self.station, self.arm, self.cameras = station, arm, list(cameras)
        self.units = Units.load()
        self.camera_model = CameraModel.load(STAND_CALIBRATION) if STAND_CALIBRATION.exists() else None

    @classmethod
    @asynccontextmanager
    async def connect(cls, cameras: Sequence[str] = CAMERAS) -> AsyncIterator["Robot"]:
        async with StationClient() as station:
            yield cls(station, await station.resolve_arm_name(None), cameras)

    async def _arm_state(self):
        return await self.station.arm(self.arm).state()

    def _feedback_problems(self, arm) -> list[str]:
        problems = []
        if arm.fault:
            problems.append(f"station fault: {arm.fault}")
        if arm.gripper_opening is None or not np.isfinite(arm.gripper_opening):
            problems.append("no valid gripper feedback")
        else:
            ticks = round(float(self.units.gripper_steps(arm.gripper_opening)))
            lo, hi = self.units.gripper_range
            if not lo <= ticks <= hi:
                problem = f"gripper (motor 6) reads {ticks} ticks, outside calibrated range {lo}–{hi}"
                # A wrapped reading can look plausible after removing one turn.
                # Never feed a corrected value to the controller or enable on it.
                if lo <= ticks - 4096 <= hi or lo <= ticks + 4096 <= hi:
                    problem += ". Possible one-turn encoder offset. Keep torque off and check gripper calibration."
                problems.append(problem)
        return problems

    async def check(self) -> list[str]:
        """Problems that should stop a run (empty list = ready). No motion."""
        arm = await self._arm_state()
        problems = self._feedback_problems(arm)
        if mode(arm) in ("disconnected", "faulted"):
            problems.append(f"arm is {arm.mode} (USB or servo power?)")
        if arm.active_trip:
            problems.append(f"active trip: {arm.active_trip}")
        if arm.interlocks:
            problems.append(f"interlocks: {arm.interlocks}")
        for camera in self.cameras:
            try:
                frame = await self.station.camera_jpeg(camera)
                jpeg = frame if isinstance(frame, (bytes, bytearray)) else frame.jpeg
                image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                expected = None
                if camera == "stand" and self.camera_model is not None:
                    expected = (self.camera_model.width, self.camera_model.height)
                elif camera == "wrist" and sys.platform == "darwin":
                    mac = robot_config()["macos"]
                    expected = (mac["wrist_width"], mac["wrist_height"])
                if image is None:
                    problems.append(f"{camera} camera returned an invalid image")
                elif expected and image.shape[1::-1] != expected:
                    problems.append(f"{camera} camera is {image.shape[1]}x{image.shape[0]}, expected "
                                    f"{expected[0]}x{expected[1]}. Check stand and wrist assignments.")
            except Exception as error:
                problems.append(f"camera {camera} unavailable: {type(error).__name__}")
        if self.camera_model is None:
            problems.append(f"no stand calibration at {STAND_CALIBRATION}")
        return problems

    @staticmethod
    def require_ready(problems: list[str]) -> None:
        if problems:
            raise RobotNotReady("; ".join(problems))

    async def observe(self) -> Observation:
        """Arm state and the latest frame of every camera. Raises if a camera is unavailable."""
        arm = await self._arm_state()
        images, times = {}, {}
        for camera in self.cameras:
            frame = await self.station.camera_jpeg(camera)
            jpeg = frame if isinstance(frame, (bytes, bytearray)) else frame.jpeg
            images[camera] = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            times[camera] = getattr(frame, "captured_at_unix_ns", None) or time.time_ns()
        sampled = arm.sampled_unix_nano
        sampled = int(getattr(sampled, "root", sampled) or time.time_ns())
        if not arm.measured_joints:
            raise RobotNotReady(f"no joint feedback (arm is {mode(arm)})")
        tool = tuple(float(c) for c in arm.tool.position) if getattr(arm, "tool", None) else None
        return Observation(sampled, np.array(arm.measured_joints, float),
                           float(arm.gripper_opening), images, times, tool)

    async def enable(self) -> None:
        arm = self.station.arm(self.arm)
        state = await arm.state()
        self.require_ready(self._feedback_problems(state))
        if mode(state) == "holding":
            return
        result = await arm.enable()
        if not result.completed:
            detail = result.detail or str(result)
            raise RobotNotReady(f"could not enable the arm: {detail[:200]}{startup_hint(detail)}")

    @asynccontextmanager
    async def session(self, task: str, controllers: Sequence[str], *, enable: bool = True) -> AsyncIterator[Session]:
        """Held lease and full recording (and an enabled arm unless enable=False, e.g. dry runs).
        The run folder is finalised on exit; a failure there is reported, not raised over the original error."""
        log = RunLog(task, controllers, self.cameras)
        outcome: dict = {}
        try:
            if enable:
                await self.enable()
            async with self.station.holding_lease(task, required_cameras=self.cameras) as lease:
                await log.start_recording(self.station)
                yield Session(self, lease, log, outcome)
        except BaseException as error:
            outcome["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            try:
                await log.finish(self.station, outcome)
            except Exception as error:
                print(f"finalising the run log failed: {type(error).__name__}: {error} ({log.dir})")

    async def park(self, *, slow: bool = False) -> bool:
        """Return to the saved rest pose once and verify torque release.

        For a slow return use RUA's joint move with explicit motion limits. This
        leaves the jaw opening alone. The station's rehome has no speed option.
        """
        arm = self.station.arm(self.arm)
        start = await arm.state()
        if mode(start) == "disabled":
            return True
        if (mode(start) != "holding" or start.active_command or start.fault or start.active_trip
                or start.interlocks):
            print("park: arm unavailable for a return to rest")
            return False
        if slow and start.last_command:
            completion = getattr(start.last_command.phase, "completion", None)
            if not completion or completion.outcome not in {"completed", "stopped_short"}:
                print("park: previous command did not settle normally, check the arm")
                return False
        rest = np.asarray(start.rest_pose or [], float)
        if rest.shape != (len(JOINTS),) or not np.isfinite(rest).all():
            print("park: no valid saved rest pose")
            return False
        async with self.station.holding_lease("park") as lease:
            mover = lease.arm(self.arm)
            if slow:
                result = await mover.move_to_joints(rest.tolist(), max_joint_speed=.4, max_joint_acceleration=.85,
                                                    max_joint_jerk=5., expected_revision=start.revision)
            else:
                result = await mover.rehome(expected_revision=start.revision)
        state = await arm.state()
        measured = np.asarray(state.measured_joints or [], float)
        error = float(np.max(np.abs(measured - rest))) if rest.shape == measured.shape else float("inf")
        if (not result.completed or not error <= PARK_TOLERANCE_RAD or mode(state) != "holding"
                or state.active_command or state.fault or state.active_trip or state.interlocks):
            print(f"park: arm is {error:.3f} rad from rest ({result.outcome}, {(result.detail or '')[:120]})")
            return False
        release = await arm.disable(expected_revision=state.revision)
        return release.completed and mode(await arm.state()) == "disabled"


async def _check_station() -> int:
    """Read feedback and camera frames without enabling the arm or acquiring a lease."""
    try:
        async with Robot.connect() as robot:
            problems = await robot.check()
    except ConnectionError as error:
        problems = [str(error)]
    if problems:
        print("Not ready:\n  " + "\n  ".join(problems))
        return 2
    print("Station checks passed. No motion requested.")
    return 0


if __name__ == "__main__":
    import asyncio

    raise SystemExit(asyncio.run(_check_station()))
