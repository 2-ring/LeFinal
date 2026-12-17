"""MolmoAct2 drives the arm through RUA's joint stream.

Each step: observe (stand + wrist + joints, as in training) -> request an action chunk from the
remote MolmoAct2 server -> decode base close and check all positions -> select non-stale steps -> rate checks ->
convert LeRobot degrees/percent to RUA radians/opening -> stream the steps at 30 Hz. RUA still
enforces joint limits, tracking and trips on every goal; a background feeder resends the
current goal while the next chunk is being computed, so the stream does not lapse (stream.py).

Safety (config/vla.toml, safety.py): the attempt stops if a camera is unavailable (observe raises);
chunks that are non-finite, too stale, or whose first played step is far from the commanded or
measured pose are not played (MolmoAct2 can jump 30-70 deg from unfamiliar poses); every step is
clamped below RUA's stream speed cap. dry_run observes, infers and converts but streams nothing.
"""

from __future__ import annotations

import asyncio
import math
import os
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from autotune.policies.controller import AttemptResult
from autotune.policies.vla.client import MolmoClient, in_daemon_thread
from autotune.policies.vla.safety import decode_base_close, playable, safe_steps
from autotune.policies.vla.stream import JointStream, StreamRefused
from autotune.paths import CONFIG_DIR
from autotune.robot.robot import (
    CameraUnavailable, MAX_WRIST_AGE_NS, Observation, RobotNotReady, Session, check_wrist_recovery, wrist_problem,
)

CONFIG = CONFIG_DIR / "vla.toml"
SIZE = 224


@dataclass(frozen=True)
class VLAConfig:
    endpoint: str
    deployment: str
    semantics: str
    encoding: str
    connect_timeout_s: float
    infer_timeout_s: float
    hz: int
    steps_per_chunk: int
    default_max_seconds: float
    min_playable_steps: int
    max_stale_replans: int
    max_start_jump_deg: float
    max_rejected_replans: int
    max_step_deg: float
    max_gripper_step_pct: float
    stream_max_joint_speed: float
    decode_base_close: bool = False

    @classmethod
    def load(cls, path: Path = CONFIG) -> "VLAConfig":
        raw = tomllib.loads(Path(path).read_text())
        server, execution, safety = raw["server"], raw["execution"], raw["safety"]
        server = {**server, "endpoint": os.environ.get("VLA_ENDPOINT", server["endpoint"]),
                  "deployment": os.environ.get("VLA_DEPLOYMENT", server["deployment"])}
        cfg = cls(**server, **execution, **safety)
        if cfg.max_step_deg * cfg.hz > math.degrees(cfg.stream_max_joint_speed) + 1e-9:
            raise ValueError(f"max_step_deg x hz ({cfg.max_step_deg * cfg.hz:.0f} deg/s) exceeds the stream cap "
                             f"({math.degrees(cfg.stream_max_joint_speed):.0f} deg/s); the clamp would not bind")
        return cfg


def policy_features(obs: Observation, state: np.ndarray) -> dict[str, np.ndarray]:
    """The exact inputs MolmoAct2 was trained on: cam0 = stand, cam1 = wrist, whole view at 224x224 RGB."""
    def rgb(bgr):
        return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return {"observation.state": state, "observation.images.cam0": rgb(obs.images["stand"]),
            "observation.images.cam1": rgb(obs.images["wrist"])}


class VLAController:
    name = "vla"

    def __init__(self, config: VLAConfig | None = None, dry_run: bool = False) -> None:
        self.cfg = config or VLAConfig.load()
        self.dry_run = dry_run
        self._molmo: MolmoClient | None = None
        self._connecting: asyncio.Future | None = None

    async def connect(self) -> None:
        """Connect once. A connect that outlives connect_timeout_s keeps going and is reused by the next
        attempt: the server admits one client per deployment, so a second connect would be refused."""
        if self._molmo is not None:
            return
        if self._connecting is None or (self._connecting.done() and self._connecting.exception()):
            self._connecting = asyncio.ensure_future(in_daemon_thread(MolmoClient, self.cfg, timeout=600))
        self._molmo = await asyncio.wait_for(asyncio.shield(self._connecting), self.cfg.connect_timeout_s)

    def close(self) -> None:
        if self._molmo is None and self._connecting is not None and self._connecting.done() \
                and not self._connecting.exception():
            self._molmo = self._connecting.result()
        self._connecting = None
        if self._molmo is not None:
            self._molmo.close()
            self._molmo = None

    async def attempt(self, session: Session, goal: str, max_seconds: float | None = None) -> AttemptResult:
        robot, log, cfg = session.robot, session.log, self.cfg
        started_ns = time.time_ns()
        budget = cfg.default_max_seconds if max_seconds is None else max_seconds
        period = 1 / cfg.hz

        def new_stream() -> JointStream:
            return JointStream(session.lease, session.arm, cfg.stream_max_joint_speed, period,
                               on_send=lambda t, joints, opening: log.append(
                                   "stream_goals.jsonl", {"t_ns": t, "joints": joints, "gripper_opening": opening}))

        stream = new_stream()
        stopped_by, report, chunks, streamed, stale_replans, rejected_run = "time_limit", "", 0, 0, 0, 0
        phase = "connect"
        connect_start = time.monotonic()
        connect_s = None
        artifact = None
        wrist_stop = None
        try:
            await self.connect()  # connection time does not count against the motion budget
            artifact = getattr(self._molmo, "artifact_identity", None)
            connect_s = round(time.monotonic() - connect_start, 3)
            deadline = time.monotonic() + budget
            target = None  # current commanded pose in LeRobot units
            while time.monotonic() < deadline:
                phase = "observe"
                try:
                    obs = await robot.observe()
                except CameraUnavailable as error:
                    if error.name != "wrist":
                        raise
                    problem = "wrist camera unavailable"
                else:
                    problem = wrist_problem(obs)
                if problem:
                    # Do not infer from a frozen view or leave the feeder running while waiting.
                    stopped_by = "fault" if streamed or stream.is_open else "refused"
                    session.wrist_recovery_pending = True
                    report = problem
                    if problem == "stale wrist image":
                        age_ms = (time.time_ns() - obs.image_t_ns["wrist"]) / 1e6
                        report += f" ({age_ms:.0f} ms old, limit {MAX_WRIST_AGE_NS / 1e6:.0f} ms)"
                        if (age_ms > MAX_WRIST_AGE_NS / 1e6 and streamed and stream.is_open
                                and stream.command_id and not self.dry_run):
                            stream.check()
                            wrist_stop = stream.command_id
                    report += ". Discarding the pending chunk."
                    break
                if time.monotonic() >= deadline:
                    break
                measured = obs.lerobot_state(robot.units)
                current = measured if target is None else target
                # LeRobot expects the capture time on the client's monotonic clock
                captured_unix = obs.image_t_ns.get("stand", obs.t_ns) / 1e9
                captured_mono = time.monotonic() - (time.time() - captured_unix)
                phase = "infer"
                actions = await in_daemon_thread(self._molmo.chunk, policy_features(obs, measured), goal, captured_mono,
                                                 timeout=cfg.infer_timeout_s)
                if time.monotonic() >= deadline:
                    break  # never play a late response
                stale = round((time.monotonic() - captured_mono) * cfg.hz)  # steps already in the past
                latency = time.monotonic() - captured_mono
                chunks += 1
                actions = np.asarray(actions, dtype=float)
                window = playable(len(actions) if actions.ndim else 0, stale, cfg.steps_per_chunk, cfg.min_playable_steps)
                decoded = decode_base_close(actions, cfg, robot.units, artifact)
                entry = {"chunk": chunks, "latency_s": round(latency, 3), "stale_steps": stale}
                if decoded is not actions:
                    entry.update(raw_gripper_pct=actions[:, 5].tolist(), close_floor_pct=float(decoded[:, 5].min()),
                                 close_steps_adjusted=int(np.count_nonzero(decoded[:, 5] != actions[:, 5])))
                steps, jump, problem = safe_steps(decoded, current, cfg, measured, units=robot.units,
                                                  window=window)
                if window is None and not problem:  # valid but too few non-stale steps left
                    log.append("vla.jsonl", {**entry,
                                             "rejected": f"too stale ({max(0, len(actions) - stale)} steps left, "
                                                         f"need {cfg.min_playable_steps}); re-planning"})
                    stale_replans += 1
                    if stale_replans > cfg.max_stale_replans:
                        stopped_by, report = "error", f"{stale_replans} consecutive chunks arrived too stale to play"
                        break
                    continue
                stale_replans = 0
                first = (actions[window.start] if window is not None and actions.shape[1:] == (6,) else None)
                log.append("vla.jsonl", {**entry,
                                         "state": measured.round(2).tolist(),
                                         "first_action": first.tolist() if first is not None and np.isfinite(first).all() else None,
                                         "start_jump_deg": round(jump, 1) if math.isfinite(jump) else None, "rejected": problem,
                                         "rejected_actions": actions.tolist() if problem and np.isfinite(actions).all() else None,
                                         "played": None if steps is None else steps.round(2).tolist()})
                phase = "stream"
                if steps is None:  # re-plan from a fresh observation; give up only after several in a row
                    rejected_run += 1
                    print(f"[vla] rejected chunk {chunks}: {problem}", flush=True)
                    # End the keep-alive as well. A replacement stream starts from
                    # fresh feedback, never from a previously commanded target.
                    if stream.is_open:
                        error = await stream.close()
                        stream = new_stream()
                        if error:
                            raise StreamRefused(error)
                    target = None
                    try:
                        problems = await robot.check()
                    except Exception as error:
                        raise RobotNotReady(f"station check failed after rejection: {error}") from error
                    robot.require_ready(problems)
                    if rejected_run > cfg.max_rejected_replans:
                        stopped_by, report = "refused", f"{rejected_run} consecutive chunks rejected; last: {problem}"
                        break
                    continue
                rejected_run = 0
                joints, openings = robot.units.from_lerobot(steps)
                if self.dry_run:
                    await asyncio.sleep(min(len(steps) * period, max(0, deadline - time.monotonic())))
                    target = steps[-1]
                    continue
                for j, g in zip(joints, openings):
                    tick = time.monotonic()
                    if tick >= deadline:
                        break
                    await stream.send(j, g)
                    streamed += 1
                    await asyncio.sleep(max(0.0, min(tick + period, deadline) - time.monotonic()))
                target = steps[-1]
            stream.check()
            report = report or f"{chunks} chunks, {streamed} streamed steps" + (" (dry run)" if self.dry_run else "")
        except RobotNotReady as error:
            stopped_by, report = "fault", f"station not ready: {error}"
        except StreamRefused as error:
            stopped_by, report = "fault", f"stream refused: {error}"
            # Only an explicitly refused opening with zero sent goals can hand off.
            # The attempt wrapper obtains a fresh lease-cleared view and rechecks
            # station readiness before allowing Astra to plan from scratch.
            if error.reason == "interlocked" and not stream.is_open and streamed == 0:
                try:
                    if not await check_wrist_recovery(session.station, session.arm):
                        stopped_by = "refused"
                        session.wrist_recovery_pending = True
                        report += ". Waiting for wrist recovery before handoff."
                except Exception as check_error:
                    report += f". Recovery unavailable: {check_error}"
        except (TimeoutError, asyncio.TimeoutError) as error:
            budget_s = {"connect": cfg.connect_timeout_s, "infer": cfg.infer_timeout_s}.get(phase)
            limit = f" (budget {budget_s:g}s)" if budget_s is not None else ""
            stopped_by, report = "error", f"VLA {phase} timed out{limit}: {error or cfg.endpoint}"
        except Exception as error:
            stopped_by, report = "error", f"{type(error).__name__}: {error}"
        finally:
            problem = await stream.close()  # ends the stream; the arm holds where it is
            if problem:
                stopped_by = "fault"
                report = f"{report}; {problem}"
                wrist_stop = None
        if stream.is_open and stopped_by == "time_limit":
            robot.stopped_stream_id = stream.command_id
        finished_ns = time.time_ns()
        details = {"deployment": cfg.deployment, "endpoint": cfg.endpoint, "chunks": chunks,
                   "streamed_steps": streamed, "dry_run": self.dry_run, "artifact_identity": artifact,
                   "connect_s": connect_s if connect_s is not None else round(time.monotonic() - connect_start, 3),
                   "error_phase": phase if stopped_by == "error" else None}
        if wrist_stop:
            details["stale_wrist_stream_id"] = wrist_stop
        log.action(name="vla_stream", subgoal=goal, started_ns=started_ns, finished_ns=finished_ns, text=report,
                   is_error=stopped_by in ("fault", "error"), controller=self.name,
                   data={**details, "stopped_by": stopped_by})
        print(f"[vla] {report}", flush=True)
        return AttemptResult(self.name, goal, started_ns, finished_ns, report, stopped_by, details)
