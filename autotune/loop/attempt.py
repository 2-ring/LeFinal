"""One judged attempt: observe -> controller acts (bounded) -> observe -> judge -> record.

    result = await attempt(session, controller, "grasp the purple block", max_seconds=20)

The building block of the improvement loop. Works for any controller. The judge defaults to the
VLM verifier; the sub-goal cycle passes one that adds geometric evidence. The result,
verdict and any tags (e.g. {"phase": "vla_attempt", "cycle": 3}) go to the run's attempts.jsonl.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable
from dataclasses import asdict


from autotune.judging.verifier import Verdict, verify
from autotune.policies.controller import AttemptResult, Controller
from autotune.robot.robot import CameraUnavailable, MAX_WRIST_AGE_NS, Observation, RobotNotReady, Session, mode, stationary_view

SETTLE_S = 0.3  # let the scene settle before the "after" view
WRIST_RECHECK_S = 2.0  # bounded, stationary check after closing a stale-image stream

Judge = Callable[[Observation, Observation, AttemptResult], Verdict]


async def _confirmed_stop(session: Session, stream_id: str) -> int:
    """Require the same stopped stream, an idle arm and an uninterrupted lease."""
    state = await session.station.arm(session.arm).state()
    last = state.last_command
    done = getattr(last.phase, "completion", None) if last else None
    if (session.station.lease_lost.is_set() or mode(state) != "holding" or state.active_command
            or state.active_trip or state.fault or state.interlocks or state.recovery_issue
            or not last or last.command_id != stream_id or last.command.kind != "joint_stream"
            or not done or done.outcome != "stopped" or session.outcome.get("withdrawal_pending")):
        raise RobotNotReady("Could not confirm a clean stop of the interrupted Molmo stream")
    return state.revision


async def _after_wrist_stop(session: Session, stream_id: str) -> tuple[Observation, int]:
    """Wait briefly with no feeder running. Never reuse the interrupted prediction."""
    async with asyncio.timeout(WRIST_RECHECK_S):
        revision = await _confirmed_stop(session, stream_id)
        # Require two distinct, fresh captures even if one good image is already available.
        session.wrist_recovery_pending = True
        view = await stationary_view(session)
        if await _confirmed_stop(session, stream_id) != revision:
            raise RobotNotReady("Station changed during wrist recovery")
        now = time.time_ns()
        if not all(0 <= now - timestamp <= MAX_WRIST_AGE_NS for timestamp in
                   (view.t_ns, view.image_t_ns.get("stand", 0), view.image_t_ns.get("wrist", 0))):
            raise RobotNotReady("Camera or arm feedback stale after recovery")
        return view, revision


async def attempt(session: Session, controller: Controller, goal: str, max_seconds: float | None = None,
                  task: str | None = None, *, judge: Judge | None = None, tags: dict | None = None,
                  recover_stale_wrist: bool = False) -> AttemptResult:
    if session.outcome.get("withdrawal_pending"):
        raise RobotNotReady("Cannot start another attempt before release clearance is confirmed")
    robot = session.robot
    before = await stationary_view(session)
    result = await controller.attempt(session, goal, max_seconds)
    if session.outcome.get("withdrawal_pending"):
        # A positive placement verdict cannot authorize another controller or reset.
        result.stopped_by = "fault"
        result.report += " Clearance after release is unconfirmed."
    await asyncio.sleep(SETTLE_S)
    stream_id = result.details.get("stale_wrist_stream_id")
    recheck = (recover_stale_wrist and result.controller == "vla" and result.stopped_by == "fault"
               and stream_id and not session.outcome.get("withdrawal_pending"))
    try:
        if recheck:
            print("Molmo stream stopped. Checking wrist camera before judging.", flush=True)
            after, revision = await _after_wrist_stop(session, stream_id)
        else:
            after = await stationary_view(session, allow_recovery=result.stopped_by != "fault")
    except (CameraUnavailable, RobotNotReady, TimeoutError, ConnectionError) as error:
        result.stopped_by = "fault"
        reason = "Wrist recovery timed out" if recheck and isinstance(error, TimeoutError) else str(error)
        result.verdict = Verdict(None, f"{result.report} No final observation: {reason}", source="station")
    else:
        result.verdict = await _judge(judge, goal, before, after, result, task)
        if recheck:
            # Verification can take seconds. Never authorize a handoff on an old station check.
            try:
                problems = await robot.check()
                if problems or await _confirmed_stop(session, stream_id) != revision:
                    raise RobotNotReady("; ".join(problems) or "Station changed during verification")
                if result.verdict.error or (result.verdict.success is None and result.verdict.task_done is not True):
                    raise RobotNotReady("Scene verification was inconclusive")
            except Exception as error:
                result.stopped_by = "fault"
                result.verdict = Verdict(None, f"Wrist recovery failed: {error}", source="station")
            else:
                result.stopped_by = "wrist_recovered"
                result.report += " Wrist feed recovered and scene rechecked."
                print("Wrist feed recovered and scene rechecked. Discarded the old prediction.", flush=True)
    if result.stopped_by == "refused":
        # A trip during verification must prevent fallback to another controller.
        try:
            problems = await robot.check()
        except Exception as error:
            problems = [f"station check failed: {error}"]
        if problems:
            result.stopped_by = "fault"
            result.report += "; " + "; ".join(problems)
    session.log.append("attempts.jsonl", {**(tags or {}), **asdict(result), "verdict": result.verdict.to_dict()})
    return result


async def _judge(judge, goal, before, after, result, task):
    if judge is None:
        return await asyncio.to_thread(verify, goal, before.images, after.images,
                                       robot_result=result.report, task=task)
    verdict = judge(before, after, result)
    return await verdict if inspect.isawaitable(verdict) else verdict
