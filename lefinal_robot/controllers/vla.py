"""MolmoAct2 drives the arm through RUA's joint stream.

Each step: observe (stand + wrist + joints, as in training) -> request an action chunk from the
remote MolmoAct2 server -> drop the steps that went stale during the request -> safety checks ->
convert LeRobot degrees/percent to RUA radians/opening -> stream the steps at 30 Hz. RUA still
enforces joint limits, tracking and trips on every goal; a background feeder resends the
current goal while the next chunk is being computed, so the stream does not lapse.

Safety (config/vla.toml): refuse without the wrist camera; reject a chunk whose first played
step is far from the current target (MolmoAct2 can jump 30-70 deg from unfamiliar poses);
clamp every step; cap the stream's joint speed. dry_run builds observations and converts
actions but streams nothing.
"""

from __future__ import annotations

import asyncio
import os
import time
import tomllib
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lefinal_robot.controllers import AttemptResult
from lefinal_robot.paths import ROOT
from lefinal_robot.robot import Observation, Session

CONFIG = ROOT / "config" / "vla.toml"
SIZE = 224


@dataclass(frozen=True)
class VLAConfig:
    endpoint: str
    deployment: str
    semantics: str
    encoding: str
    hz: int
    steps_per_chunk: int
    default_max_seconds: float
    max_start_jump_deg: float
    max_step_deg: float
    max_gripper_step_pct: float
    stream_max_joint_speed: float

    @classmethod
    def load(cls, path: Path = CONFIG) -> "VLAConfig":
        raw = tomllib.loads(Path(path).read_text())
        server, execution, safety = raw["server"], raw["execution"], raw["safety"]
        server = {**server, "endpoint": os.environ.get("VLA_ENDPOINT", server["endpoint"]),
                  "deployment": os.environ.get("VLA_DEPLOYMENT", server["deployment"])}
        return cls(**server, **execution, **safety)


def policy_features(obs: Observation, state: np.ndarray) -> dict[str, np.ndarray]:
    """The exact inputs MolmoAct2 was trained on: cam0 = stand, cam1 = wrist, whole view at 224x224 RGB."""
    def rgb(bgr):
        return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return {"observation.state": state, "observation.images.cam0": rgb(obs.images["stand"]),
            "observation.images.cam1": rgb(obs.images["wrist"])}


def safe_steps(actions: np.ndarray, current: np.ndarray, cfg: VLAConfig) -> tuple[np.ndarray | None, float]:
    """Clamp a run of (N,6) LeRobot actions so each step moves at most max_step from the last.

    Returns (None, jump) if the first step is more than max_start_jump_deg from `current`."""
    jump = float(np.abs(actions[0, :5] - current[:5]).max())
    if jump > cfg.max_start_jump_deg:
        return None, jump
    limit = np.array([cfg.max_step_deg] * 5 + [cfg.max_gripper_step_pct])
    out, previous = np.empty_like(actions), current.astype(float)
    for i, target in enumerate(actions):
        previous = previous + np.clip(target - previous, -limit, limit)
        out[i] = previous
    return out, jump


class MolmoClient:
    """Blocking LeRobot remote-inference client for one admitted CHUNK session (see notes in README)."""

    def __init__(self, cfg: VLAConfig) -> None:
        from lerobot.inference import RemoteInferenceConfig
        from lerobot.policies.chunk import ExecutionMode
        from lerobot.remote_inference.client import RemoteClient

        self.cfg = cfg
        self._mode = ExecutionMode.CHUNK
        remote = RemoteInferenceConfig(endpoint=cfg.endpoint, deployment=cfg.deployment, semantics=cfg.semantics,
                                       encoding=cfg.encoding, chunk_merge="append")
        self.client = RemoteClient.connect(remote)
        caps = self.client.capabilities
        self.client.admit(features=caps.features, action_feature=caps.action_feature, semantics=cfg.semantics,
                          action_interval=caps.action_interval, mode=self._mode)  # one session per deployment

    def chunk(self, features: dict[str, np.ndarray], task: str, capture_time: float) -> np.ndarray:
        from lerobot.inference.contracts import ObservationSnapshot
        from lerobot.inference.execution import ChunkRequest
        from lerobot.policies.rtc.action_queue import QueueSnapshot

        c = self.client
        observation = ObservationSnapshot(features=features, capture_time=capture_time, task=task,
                                          observation_id=uuid.uuid4().hex)
        request = ChunkRequest(observation, QueueSnapshot(c.generation, 0, 0, None, None, ()), uuid.uuid4().hex,
                               c.generation, self._mode, 0, time.monotonic())
        return c.infer(request).canonical_actions.numpy()  # (steps, 6) LeRobot degrees + gripper %

    def close(self) -> None:
        self.client.close()


class VLAController:
    name = "vla"

    def __init__(self, config: VLAConfig | None = None, dry_run: bool = False) -> None:
        self.cfg = config or VLAConfig.load()
        self.dry_run = dry_run
        self._molmo: MolmoClient | None = None

    async def connect(self) -> None:
        if self._molmo is None:
            self._molmo = await asyncio.to_thread(MolmoClient, self.cfg)

    def close(self) -> None:
        if self._molmo is not None:
            self._molmo.close()
            self._molmo = None

    async def attempt(self, session: Session, goal: str, max_seconds: float | None = None) -> AttemptResult:
        from hebbian_rua.client.contract.station_api import StationStreamJointsCommand
        from hebbian_rua.client.contract.station_api import CommandRefused

        robot, log, cfg = session.robot, session.log, self.cfg
        await self.connect()
        started_ns = time.time_ns()
        deadline = time.monotonic() + (max_seconds or cfg.default_max_seconds)
        period = 1 / cfg.hz
        operation = uuid.uuid4()
        state = {"seq": 0, "goal": None, "open": False}
        stopped_by, report, chunks, streamed = "time_limit", "", 0, 0

        async def send(joints: np.ndarray, opening: float) -> None:
            """Open the stream on the first goal, then update it."""
            if not state["open"]:
                answer = await session.lease.send(session.arm, StationStreamJointsCommand(
                    joints=[float(j) for j in joints], gripper_opening=float(opening),
                    max_joint_speed=cfg.stream_max_joint_speed), operation_id=operation)
                if isinstance(answer, CommandRefused):
                    raise RuntimeError(f"stream refused: {answer.reason}: {answer.detail}")
                state["open"] = True
            else:
                state["seq"] += 1
                answer = await session.lease.update_stream_goal(
                    operation, state["seq"], [float(j) for j in joints], gripper_opening=float(opening))
                if isinstance(answer, CommandRefused):
                    raise RuntimeError(f"stream goal refused: {answer.reason}: {answer.detail}")
            state["goal"] = (joints, opening)

        async def keep_alive() -> None:
            """Resend the current goal while the next chunk is computed, so the stream does not lapse."""
            while True:
                await asyncio.sleep(period)
                if state["open"] and state["goal"] is not None:
                    await send(*state["goal"])

        feeder = None
        try:
            target = None  # current commanded pose in LeRobot units
            while time.monotonic() < deadline:
                obs = await robot.observe()  # raises if the wrist (or stand) camera is unavailable
                measured = obs.lerobot_state(robot.units)
                current = measured if target is None else target
                requested = time.monotonic()
                actions = await asyncio.to_thread(self._molmo.chunk, policy_features(obs, measured), goal,
                                                  obs.image_t_ns.get("stand", obs.t_ns) / 1e9)
                latency = time.monotonic() - requested
                stale = min(round(latency * cfg.hz), len(actions) - 1)
                steps, jump = safe_steps(actions[stale:stale + cfg.steps_per_chunk], current, cfg)
                chunks += 1
                log.append("vla.jsonl", {"chunk": chunks, "latency_s": round(latency, 3), "stale_steps": stale,
                                         "state": measured.round(2).tolist(), "first_action": actions[stale].round(2).tolist(),
                                         "start_jump_deg": round(jump, 1), "rejected": steps is None,
                                         "played": None if steps is None else steps.round(2).tolist()})
                if steps is None:
                    stopped_by = "refused"
                    report = f"chunk {chunks} started {jump:.0f} deg from the current pose (limit {cfg.max_start_jump_deg})"
                    break
                joints, openings = robot.units.from_lerobot(steps)
                if self.dry_run:
                    await asyncio.sleep(len(steps) * period)
                    target = steps[-1]
                    continue
                if feeder is None:
                    await send(joints[0], openings[0])
                    feeder = asyncio.create_task(keep_alive())
                for j, g in zip(joints, openings):
                    tick = time.monotonic()
                    await send(j, g)
                    streamed += 1
                    await asyncio.sleep(max(0.0, period - (time.monotonic() - tick)))
                target = steps[-1]
            report = report or f"{chunks} chunks, {streamed} streamed steps" + (" (dry run)" if self.dry_run else "")
        except Exception as error:
            stopped_by, report = ("fault" if "refused" in str(error) else "error"), f"{type(error).__name__}: {error}"
        finally:
            if feeder is not None:
                feeder.cancel()
                await asyncio.gather(feeder, return_exceptions=True)
            if state["open"]:
                await session.lease.stop_arm(session.arm)  # end the stream; the arm holds where it is
        finished_ns = time.time_ns()
        log.action(name="vla_stream", subgoal=goal, started_ns=started_ns, finished_ns=finished_ns, text=report,
                   is_error=stopped_by in ("fault", "error"), controller=self.name,
                   data={"deployment": cfg.deployment, "chunks": chunks, "streamed_steps": streamed,
                         "dry_run": self.dry_run, "stopped_by": stopped_by})
        print(f"[vla] {report}", flush=True)
        return AttemptResult(self.name, goal, started_ns, finished_ns, report, stopped_by,
                             {"deployment": cfg.deployment, "chunks": chunks, "streamed_steps": streamed,
                              "dry_run": self.dry_run})
