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

import asyncio
import re
import sys
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np

from autotune.robot.sensing.camera_model import CameraModel
from autotune.robot.sensing.wrist import MAX_WRIST_AGE_NS, wrist_frame_problem
from autotune.paths import STAND_CALIBRATION, robot_config
from autotune.robot.recording.runlog import RunLog
from autotune.robot.units import JOINTS, Units

if TYPE_CHECKING:
    from hebbian_rua import StationClient


class CameraUnavailable(RuntimeError):
    """Camera failure reported by the observation source."""

    def __init__(self, name: str, message: str):
        super().__init__(message)
        self.name = name


CAMERAS = tuple(robot_config()["cameras"])  # ("stand", "wrist"): cam0, cam1 for the policies


PARK_TOLERANCE_RAD = 0.06  # arm joints must be this close to RUA's rest pose before torque is released
PARK_CAMERA_WAIT_S = 25  # allow a stalled wrist camera to restart before giving up on parking
WRIST_RECOVERY_S = 30.


class RobotNotReady(RuntimeError):
    pass


async def check_wrist_recovery(station, arm: str) -> bool:
    """Return False only for a wrist interlock. Raise on other failures or loss of control."""
    state = await station.arm(arm).state()
    if station.lease_lost.is_set():
        raise RobotNotReady("Lost control during wrist camera recovery")
    if (mode(state) != "holding" or state.active_command or state.fault or state.active_trip
            or any(lock.kind != "required_camera_unavailable" or lock.camera != "wrist"
                   for lock in state.interlocks)):
        raise RobotNotReady("Arm unavailable during wrist camera recovery")
    return not state.interlocks


def wrist_problem(view: Observation) -> str | None:
    if getattr(view, "wrist_blocked", False):
        return "wrist camera interlocked"
    wrist = getattr(view, "image_t_ns", {}).get("wrist")
    if wrist is not None and not 0 <= time.time_ns() - wrist <= MAX_WRIST_AGE_NS:
        return "stale wrist image"
    if "wrist" in view.images or wrist is not None:
        return wrist_frame_problem(view.images.get("wrist"))
    return None


async def stationary_view(session: Session, *, allow_recovery: bool = True) -> Observation:
    """Retry snapshots between attempts. Never wait inside an active VLA stream."""
    robot = session.robot
    started = time.time_ns()
    previous_ns = None
    waiting = False
    try:
        async with asyncio.timeout(WRIST_RECOVERY_S):
            while True:
                try:
                    view = await robot.observe()
                except CameraUnavailable as error:
                    if error.name != "wrist" or not allow_recovery:
                        raise
                    view = None
                    problem = "wrist camera unavailable"
                else:
                    problem = wrist_problem(view)
                    if not problem and not session.wrist_recovery_pending:
                        return view
                    if not allow_recovery:
                        raise RobotNotReady(problem or "wrist recovery unconfirmed")
                if not waiting:
                    reason = problem or "confirming wrist recovery"
                    print(f"Waiting for fresh views and wrist camera clearance ({reason})", flush=True)
                    session.wrist_recovery_pending = True
                    waiting = True
                clear = await check_wrist_recovery(robot.station, robot.arm)
                now = time.time_ns()
                # Confirm two consecutive captures. A single JPEG can slip through
                # while the media service is still restarting.
                wrist = None
                if (clear and view is not None and not problem
                        and all(t >= started and 0 <= now - t <= MAX_WRIST_AGE_NS
                                for t in (view.t_ns, *view.image_t_ns.values()))):
                    wrist = view.image_t_ns.get("wrist")
                    if wrist and previous_ns and 0 < wrist - previous_ns <= MAX_WRIST_AGE_NS:
                        session.wrist_recovery_pending = False
                        return view
                previous_ns = wrist
                if not clear:
                    # The JPEG endpoint can resume while the control lease is still blocked.
                    # Ask RUA for a lease-bound observation, then recheck the live arm state.
                    from hebbian_rua.client.contract.station_api import ObservationRequest

                    request = ObservationRequest(required_cameras=robot.cameras)
                    answer = (await session.lease.wait_for_observation(request, robot.arm, 500)).root
                    retryable = ("observation_captured", "observation_wait_timed_out", "observation_revision_changed")
                    if answer.status not in retryable and getattr(answer, "camera", None) != "wrist":
                        raise RobotNotReady(f"Camera recovery stopped: {answer.status}")
                await asyncio.sleep(.15)
    except TimeoutError as error:
        raise RobotNotReady("Wrist camera did not recover for a fresh snapshot") from error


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

    wrist_blocked: bool = False  # the camera may be streaming again before the lease clears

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
    wrist_recovery_pending: bool = False  # persists across a refused stream until a confirmed recovery

    @property
    def station(self) -> StationClient:
        return self.robot.station

    @property
    def arm(self) -> str:
        return self.robot.arm


class Robot:
    def __init__(self, station: StationClient, arm: str, cameras: Sequence[str] = CAMERAS) -> None:
        self.station, self.arm, self.cameras = station, arm, list(cameras)
        self.stopped_stream_id: str | None = None
        self.units = Units.load()
        self.camera_model = CameraModel.load(STAND_CALIBRATION) if STAND_CALIBRATION.exists() else None

    @classmethod
    @asynccontextmanager
    async def connect(cls, cameras: Sequence[str] = CAMERAS) -> AsyncIterator["Robot"]:
        from hebbian_rua import StationClient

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
                elif camera == "wrist" and (problem := wrist_frame_problem(image)):
                    problems.append(problem)
                elif camera == "wrist" and not 0 <= time.time_ns() - (
                        getattr(frame, "captured_at_unix_ns", None) or 0) <= MAX_WRIST_AGE_NS:
                    problems.append("stale or undated wrist image")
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
        from hebbian_rua.client.station_types import CameraUnavailable as StationCameraUnavailable

        arm = await self._arm_state()
        images, times = {}, {}
        for camera in self.cameras:
            try:
                frame = await self.station.camera_jpeg(camera)
            except StationCameraUnavailable as error:
                raise CameraUnavailable(error.name, str(error)) from error
            jpeg = frame if isinstance(frame, (bytes, bytearray)) else frame.jpeg
            images[camera] = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if jpeg else None
            captured = getattr(frame, "captured_at_unix_ns", None)
            # A new poll of a cached JPEG cannot confirm wrist recovery.
            if captured or camera != "wrist":
                times[camera] = captured or time.time_ns()
        sampled = arm.sampled_unix_nano
        sampled = int(getattr(sampled, "root", sampled) or time.time_ns())
        if not arm.measured_joints:
            raise RobotNotReady(f"no joint feedback (arm is {mode(arm)})")
        tool = tuple(float(c) for c in arm.tool.position) if getattr(arm, "tool", None) else None
        return Observation(sampled, np.array(arm.measured_joints, float),
                           float(arm.gripper_opening), images, times, tool,
                           wrist_blocked=any(lock.kind == "required_camera_unavailable" and lock.camera == "wrist"
                                             for lock in arm.interlocks))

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
                if enable:
                    await log.require_trace(self.station)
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

    @staticmethod
    async def _park_start(arm):
        """Wait only for camera interlocks on an idle arm. Never retry a motion command."""
        def camera_blocked(state):
            return (mode(state) == "holding" and not state.active_command and not state.fault
                    and not state.active_trip and state.interlocks
                    and all(getattr(lock, "kind", None) == "required_camera_unavailable"
                            for lock in state.interlocks))

        start = await arm.state()
        if not camera_blocked(start):
            return start
        print(f"park: waiting up to {PARK_CAMERA_WAIT_S}s for {start.interlocks} to clear "
              "before automatic return to rest", flush=True)
        last_id = getattr(start.last_command, "command_id", None)
        try:
            async with asyncio.timeout(PARK_CAMERA_WAIT_S):
                while camera_blocked(start):
                    await asyncio.sleep(.25)
                    start = await arm.state()
                    if mode(start) != "disabled" and getattr(start.last_command, "command_id", None) != last_id:
                        print("park: another command ran while waiting for the camera, check the arm")
                        return None
        except TimeoutError:
            print("park: timed out waiting for camera clearance")
            return None
        return start

    async def park(self, *, slow: bool = True) -> bool:
        """Return to the saved rest pose once and verify torque release.

        For a slow return use RUA's joint move with explicit motion limits. This
        leaves the jaw opening alone. The station's rehome has no speed option.
        """
        arm = self.station.arm(self.arm)
        start = await self._park_start(arm)
        if start is None:
            return False
        if mode(start) == "disabled":
            return True
        if (mode(start) != "holding" or start.active_command or start.fault or start.active_trip
                or start.interlocks):
            print(f"park: arm unavailable (mode={mode(start)}, busy={bool(start.active_command)}, "
                  f"fault={start.fault}, trip={start.active_trip}, interlocks={start.interlocks})")
            return False
        if slow and start.last_command:
            last = start.last_command
            completion = getattr(last.phase, "completion", None)
            # A normal Molmo window ends with an explicit stop_arm. Only accept
            # "stopped" for the exact stream this controller successfully closed.
            closed_stream = (completion and completion.outcome == "stopped" and self.stopped_stream_id
                             and last.command_id == self.stopped_stream_id and last.command.kind == "joint_stream")
            if not completion or (completion.outcome not in {"completed", "stopped_short"} and not closed_stream):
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
    raise SystemExit(asyncio.run(_check_station()))
