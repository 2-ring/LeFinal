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
from autotune.robot.units import Units

CAMERAS = tuple(robot_config()["cameras"])  # ("stand", "wrist"): cam0, cam1 for the policies


PARK_TOLERANCE_RAD = 0.06  # arm joints must be this close to RUA's rest pose before torque is released


class RobotNotReady(RuntimeError):
    pass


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

    async def check(self) -> list[str]:
        """Problems that should stop a run (empty list = ready). No motion."""
        problems = []
        arm = await self._arm_state()
        if mode(arm) in ("disconnected", "faulted"):
            problems.append(f"arm is {arm.mode} (USB or servo power?)")
        if arm.active_trip:
            problems.append(f"active trip: {arm.active_trip}")
        if arm.interlocks:
            problems.append(f"interlocks: {arm.interlocks}")
        for camera in self.cameras:
            try:
                await self.station.camera_jpeg(camera)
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
        if mode(await arm.state()) == "holding":
            return
        result = await arm.enable()
        if not result.completed:
            detail = result.detail or str(result)
            hint = (" (a joint rests just past its calibrated limit: lift the upper arm a few degrees)"
                    if "goals differ" in detail else "")
            raise RobotNotReady(f"could not enable the arm: {detail[:200]}{hint}")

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

    async def park(self) -> bool:
        """Rehome, then release torque only if the arm joints are measured at the rest pose.

        The gripper is ignored (it may be holding something). Returns whether torque was released;
        otherwise the arm is left holding wherever it stopped."""
        arm = self.station.arm(self.arm)
        if mode(await arm.state()) == "disabled":
            return True
        async with self.station.holding_lease("park") as lease:
            result = await lease.arm(self.arm).rehome()
        state = await arm.state()
        rest, measured = np.array(state.rest_pose or [], float), np.array(state.measured_joints or [], float)
        error = float(np.abs(measured - rest).max()) if rest.shape == measured.shape and rest.size else float("inf")
        if error > PARK_TOLERANCE_RAD:
            print(f"park: arm is {error:.3f} rad from rest after rehome ({result.outcome}: "
                  f"{(result.detail or '')[:120]}); leaving it holding")
            return False
        await arm.disable()
        return True
