"""Astra (gpt-6.2-astra) controls the arm by calling RUA's tools, one sub-goal per sequence.

On top of RUA's reference agent tools (rua_agent.AgentRobotTools):
* locate: Astra points at a pixel in the stand image and gets the robot-frame position from the
  calibrated stand camera, plus the image with that point marked so it can check itself.
* action_sequence declares a subgoal, or a pre-motion intent when demonstrating a fixed subgoal.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from itertools import count
from uuid import uuid4

from hebbian_rua import RobotToolCall, RobotToolResult, RobotToolSpec, filter_sequence_actions
from hebbian_rua.client.llm.robot_tools import ObservationWaitTimedOut, RequiredCameraUnavailable
from hebbian_rua.client.station_types import CameraUnavailable

from autotune.loop.config import load
from autotune.loop.vocabulary import parse
from autotune.paths import openai_api_key
from autotune.policies.controller import AttemptResult
from autotune.policies.vlm import agent as rua_agent
from autotune.policies.vlm.prompts import (
    HELD_SCHEMA, INSTRUCTIONS, INTENT_SCHEMA, SUBGOAL_INSTRUCTIONS, SUBGOAL_SCHEMA, height_hints,
)
from autotune.policies.vlm.tools import locate as locate_tool
from autotune.policies.vlm.tools import sequence, wrist
from autotune.robot.recording.runlog import RunLog
from autotune.robot.robot import MAX_WRIST_AGE_NS, WRIST_RECOVERY_S, RobotNotReady, Session, check_wrist_recovery
from autotune.robot.sensing.camera_model import CameraModel
from autotune.robot.sensing.wrist import wrist_frame_problem

MODEL = "gpt-6.2-astra"
SETTLE_NS = 100_000_000
# A load can slip just after the arm settles without changing jaw feedback.
LIFT_SETTLE_NS = 500_000_000
FRESH_TIMEOUT_S = 1.0
WRIST_CHANGE_LIMIT = .05


class StationFault(RuntimeError):
    """A current fault or trip takes precedence over another model decision."""


def with_subgoal(spec: RobotToolSpec, demo: bool = False) -> RobotToolSpec:
    schema = json.loads(json.dumps(spec.parameters_schema))
    field = "intent" if demo else "subgoal"
    schema.setdefault("properties", {})[field] = INTENT_SCHEMA if demo else SUBGOAL_SCHEMA
    schema["properties"]["held_evidence"] = HELD_SCHEMA
    schema["required"] = [*schema.get("required", []), field]
    return replace(spec, parameters_schema=schema, description=spec.description +
                   f" State the intended result in `{field}`. One sequence per turn. Send closing "
                   "as a single gripper-only step in its own turn, separate from descent and lift.")


class AstraTools(rua_agent.AgentRobotTools):
    demo: bool = False
    sequence_number: int = 0
    demo_started_ns: int | None = None
    on_sequence: Callable[[dict], None] | None = None
    camera_model: CameraModel | None = None
    stand_view: locate_tool.StandView | None = None
    opening: float | None = None
    grasp: sequence.GraspCheck | None = None
    needs_retention_check: bool = False
    wrist_at_close: bytes | None = None
    last_wrist: bytes | None = None
    trial_outcome: dict | None = None
    position_mm: tuple[float, float, float] | None = None
    carry_hover: dict | None = None
    withdrawal: sequence.Withdrawal | None = None
    release_completed: bool = False
    deadline: float | None = None
    fresh_after_ns: int | None = None
    wrist_stale: bool | None = None
    wrist_recovery_pending: bool = False
    log: RunLog | None = None
    controller_name: str = "astra"  # tag on every logged action ("reset" for scene resets)
    forced_subgoal: str | None = None  # if set, every sequence is labelled with this (Astra's own wording kept in data)

    @property
    def tools(self) -> list[RobotToolSpec]:
        specs = [with_subgoal(s, self.demo) if s.name == "action_sequence" else s for s in super().tools]
        return specs + ([locate_tool.SPEC] if self.camera_model is not None else [])

    async def _settled_capture(self, *args, **kwargs):
        # Retrieving a JPEG after a step does not mean it was captured after that step.
        after = self.fresh_after_ns
        if after:
            await asyncio.sleep(max(0, (after - time.time_ns()) / 1e9))
        while True:
            captured = await super().capture(*args, **kwargs)
            obs = captured.observation
            arm = next(a for a in obs.data["arms"] if a["arm"] == self.arm)
            fault = arm.get("fault") or arm.get("active_trip")
            if fault or arm["mode"] == "faulted":
                raise StationFault(f"{self.arm}: {fault or 'faulted'}")
            stamps = {name: frame.captured_at_unix_ns for name, frame in captured.captures.items()}
            sampled = int(arm.get("sampled_unix_nano") or 0)
            wrist_ns = stamps.get("wrist") or 0
            blocked = any(isinstance(lock, dict) and lock.get("kind") == "required_camera_unavailable"
                          and lock.get("camera") == "wrist" for lock in arm.get("interlocks", []))
            if "wrist" in self.cameras and wrist_ns and wrist_frame_problem(captured.captures["wrist"].jpeg):
                raise RequiredCameraUnavailable("wrist")
            self.wrist_stale = ("wrist" in self.cameras and
                                (blocked or not wrist_ns or wrist_ns < max(after or 0, sampled - MAX_WRIST_AGE_NS)))
            if not after:
                return captured, arm
            fresh = all((stamps.get(name) or 0) >= after for name in self.cameras)
            if (fresh and not self.wrist_stale and sampled >= after
                    and arm["mode"] == "holding" and not arm.get("active_command")):
                self.fresh_after_ns = None
                return captured, arm
            await asyncio.sleep(.025)

    async def _wrist_unavailable(self) -> bool:
        if self.wrist_stale is not None:
            return self.wrist_stale
        if "wrist" not in self.cameras:
            return False
        # Lease observations can block before the station marks the camera unavailable.
        state = await self.station.arm(self.arm).state()
        if any(lock.kind == "required_camera_unavailable" and lock.camera == "wrist"
               for lock in state.interlocks):
            return True
        try:
            async with asyncio.timeout(FRESH_TIMEOUT_S):
                frame = await self.station.camera_jpeg("wrist")
        except (CameraUnavailable, TimeoutError):
            return True
        return (not 0 <= time.time_ns() - (frame.captured_at_unix_ns or 0) <= MAX_WRIST_AGE_NS
                or wrist_frame_problem(frame.jpeg) is not None)

    async def _recover_wrist(self, *args, **kwargs):
        """Only retry observations. The next model turn decides what to do from the new views."""
        started = time.monotonic()
        previous_ns = None
        self.stand_view = None
        self.fresh_after_ns = max(self.fresh_after_ns or 0, time.time_ns())
        print(f"[{self.controller_name}] Wrist camera stalled, waiting for fresh views", flush=True)
        if self.log:
            self.log.append("camera_recovery.jsonl", {"event": "waiting", "camera": "wrist"})
        try:
            async with asyncio.timeout(WRIST_RECOVERY_S):
                while True:
                    if not await check_wrist_recovery(self.station, self.arm):
                        previous_ns = None
                    wrist_ns = None
                    try:
                        async with asyncio.timeout(FRESH_TIMEOUT_S):
                            captured, arm = await self._settled_capture(*args, **kwargs)
                    except (RequiredCameraUnavailable, CameraUnavailable) as error:
                        if getattr(error, "camera", getattr(error, "name", None)) != "wrist":
                            raise StationFault(str(error)) from error
                    except (TimeoutError, ObservationWaitTimedOut):
                        pass
                    else:
                        now = time.time_ns()
                        stamps = [int(arm["sampled_unix_nano"]), *(captured.captures[c].captured_at_unix_ns
                                                                   for c in self.cameras)]
                        if (not arm.get("interlocks") and all(0 <= now - t <= MAX_WRIST_AGE_NS for t in stamps)
                                and await check_wrist_recovery(self.station, self.arm)):
                            wrist_ns = captured.captures["wrist"].captured_at_unix_ns
                        if wrist_ns and previous_ns and 0 < wrist_ns - previous_ns <= MAX_WRIST_AGE_NS:
                            self.wrist_recovery_pending = False
                            elapsed = round(time.monotonic() - started, 2)
                            print(f"[{self.controller_name}] Wrist camera recovered after {elapsed}s", flush=True)
                            if self.log:
                                self.log.append("camera_recovery.jsonl", {"event": "recovered", "seconds": elapsed})
                            note = "Wrist feed recovered. Recheck alignment and any held object before continuing."
                            obs = captured.observation
                            return replace(captured, observation=replace(obs, text=f"{obs.text}\n{note}")), arm
                        self.fresh_after_ns = now
                    previous_ns = wrist_ns
                    await asyncio.sleep(.1)
        except RobotNotReady as error:
            raise StationFault(str(error)) from error
        except TimeoutError as error:
            raise StationFault("Timed out recovering fresh wrist camera and arm state") from error

    async def capture(self, *args, **kwargs):
        self.wrist_stale = None
        try:
            if self.wrist_recovery_pending:
                raise RequiredCameraUnavailable("wrist")
            async with asyncio.timeout(FRESH_TIMEOUT_S):
                captured, arm = await self._settled_capture(*args, **kwargs)
                if self.wrist_stale:
                    raise RequiredCameraUnavailable("wrist")
        except (RequiredCameraUnavailable, CameraUnavailable) as error:
            if getattr(error, "camera", getattr(error, "name", None)) != "wrist":
                raise StationFault(str(error)) from error
            captured, arm = await self._recover_wrist(*args, **kwargs)
        except (TimeoutError, ObservationWaitTimedOut) as error:
            if not await self._wrist_unavailable():
                raise StationFault("Timed out waiting for fresh post-action cameras and arm state") from error
            captured, arm = await self._recover_wrist(*args, **kwargs)
        obs = captured.observation
        self.opening = arm.get("gripper_opening")
        if self.opening is None or not math.isfinite(self.opening):
            raise StationFault("Missing gripper feedback")
        stand = captured.captures.get("stand")
        self.stand_view = (locate_tool.StandView(stand.jpeg, arm, stand.captured_at_unix_ns)
                           if stand else None)
        self.last_wrist = obs.cameras.get("wrist")
        self.position_mm = tuple(p * 1000 for p in arm["tool"]["position"])
        if self.withdrawal:
            # A handoff may have no close image. Require both a successful release
            # reply and fresh feedback before permitting a vertical withdrawal.
            if not self.release_completed or not self.opening > self.withdrawal.opening_before_release:
                raise StationFault("Gripper opening unconfirmed after release. Withdrawal blocked.")
            if not all(math.isfinite(v) for v in self.position_mm):
                raise StationFault("Missing tool position during withdrawal")
            if self.position_mm[2] >= self.withdrawal.clearance_mm:
                self.withdrawal = None
                self.trial_outcome.pop("withdrawal_pending", None)
                note = "Withdrawal height reached. Check both views for clearance and placement."
            else:
                note = self.withdrawal.message()
            captured = replace(captured, observation=replace(obs, text=f"{obs.text}\n{note}"))
        elif self.grasp:
            z = arm["tool"]["position"][2]
            note = self.grasp.message(self.opening, z)
            if self.grasp.lifted(z):
                self.needs_retention_check = True
                self.grasp = None
                if self.wrist_at_close:
                    # Only the two original cameras are live. Label this comparison explicitly.
                    obs = replace(obs, cameras={**obs.cameras, "wrist_at_close": self.wrist_at_close})
                    note += " wrist_at_close is the earlier view, before lifting."
            elif self.wrist_at_close is None:
                self.wrist_at_close = obs.cameras.get("wrist")
            captured = replace(captured, observation=replace(obs, text=f"{obs.text}\n{note}"))
        elif self.wrist_at_close:
            # A limited move may still have reached a useful approach height.
            if self.position_mm[2] >= self._clearance_mm():
                self.carry_hover = {"position_mm": [round(v, 1) for v in self.position_mm],
                                    "orientation": {"quaternion": [round(v, 5) for v in arm["tool"]["quaternion"]]}}
            if self.needs_retention_check:
                note = "Reassess retention in both views. Include held_evidence if continuing the carry."
                captured = replace(captured, observation=replace(obs, text=f"{obs.text}\n{note}"))
        elif self.last_wrist and not self.needs_retention_check:
            guide = wrist.guide(obs.cameras["wrist"], arm)
            if guide:
                obs = replace(obs, text=f"{obs.text}\n{guide.text}",
                              cameras={**obs.cameras, "wrist_sweep": guide.jpeg})
                captured = replace(captured, observation=obs)
        return captured

    @staticmethod
    def _clearance_mm() -> float:
        config = load()
        rim = max((obj.height_m for obj in config.objects if obj.container), default=0.)
        return max(120., (rim + config.comfortable_hover_m) * 1000)

    def _before_release(self):
        """An aborted placement must not let the runner sweep home through a container."""
        if self.trial_outcome is None:
            return
        clearance = self._clearance_mm()
        if self.position_mm[2] >= clearance:
            return
        approach = self.carry_hover
        if approach and math.dist(approach["position_mm"][:2], self.position_mm[:2]) > 20:
            approach = None
        self.withdrawal = sequence.Withdrawal(self.position_mm, clearance, self.opening, approach)
        self.release_completed = False
        self.trial_outcome["withdrawal_pending"] = True

    async def locate(self, call: RobotToolCall) -> RobotToolResult:
        return locate_tool.locate(self.camera_model, self.stand_view, call)

    async def _check_carry_view(self, call_id: str) -> None:
        """Recheck after model latency. Only compare stationary images from the same pose."""
        self.wrist_stale = None
        try:
            async with asyncio.timeout(FRESH_TIMEOUT_S):
                current, arm = await self._settled_capture()
        except (TimeoutError, ObservationWaitTimedOut, RequiredCameraUnavailable, CameraUnavailable) as error:
            if isinstance(error, (RequiredCameraUnavailable, CameraUnavailable)):
                if getattr(error, "camera", getattr(error, "name", None)) != "wrist":
                    raise StationFault(str(error)) from error
            elif not await self._wrist_unavailable():
                raise StationFault("Timed out checking the wrist before carry") from error
            self.needs_retention_check = True
            self.wrist_recovery_pending = True
            self.fresh_after_ns = time.time_ns()
            raise ValueError("Wrist unavailable. Recheck the grasp using fresh views before carry.") from error
        frame = current.captures.get("wrist")
        if (arm["mode"] != "holding" or arm.get("active_command") or arm.get("interlocks")
                or not frame or not frame.captured_at_unix_ns
                or not 0 <= time.time_ns() - frame.captured_at_unix_ns <= MAX_WRIST_AGE_NS):
            raise StationFault("No current stationary wrist view before carry")
        try:
            change = wrist.changed_fraction(self.last_wrist, frame.jpeg)
        except ValueError as error:
            raise StationFault(str(error)) from error
        changed = change >= WRIST_CHANGE_LIMIT
        self.log.append("carry_checks.jsonl", dict(call_id=call_id, captured_ns=frame.captured_at_unix_ns,
                                                 changed_fraction=change, recheck=changed))
        if changed:
            self.needs_retention_check = True
            raise ValueError(f"The wrist view changed ({change:.0%} of image tiles) while the arm held "
                             "still. Check the new views for a slip before deciding whether to continue.")

    async def _check_motion(self, calls, motion, expected_revision, expected_revisions):
        """Reject the whole proposal before recording an intent or dispatching any motion."""
        if [c for c in calls if c.name not in rua_agent.MEMORY_TOOLS] != [motion]:
            raise ValueError("Send one action_sequence per turn, separate from other robot tools.")
        if self.fresh_after_ns:
            raise ValueError("Wait for fresh camera and arm observations before moving again.")
        args = motion.arguments
        steps = args.get("steps") if isinstance(args, Mapping) else None
        if not isinstance(steps, list) or not steps:
            raise ValueError("Send one nonempty sequence per turn.")
        field = "intent" if self.demo else "subgoal"
        if not isinstance(args.get(field), str) or not args[field].strip():
            raise ValueError(f"Declare the intended outcome in {field} before moving.")
        poses = sequence.check_steps(steps, self.opening, self.grasp)
        if self.withdrawal:
            if not self.release_completed:
                raise StationFault("Release unconfirmed. Withdrawal blocked.")
            self.withdrawal.check(steps, poses, self.position_mm[2])
        after_lift = self.wrist_at_close is not None and self.grasp is None
        # A placement can start with an object held by Molmo or a previous Astra attempt.
        goal = parse(self.forced_subgoal) if self.forced_subgoal else None
        placing = goal is not None and goal.kind in ("place", "place_at")
        targets = [part["gripper_opening"] for s in steps for part in [s, *s.get("waypoints", [])]
                   if part.get("gripper_opening") is not None]
        release = (after_lift and bool(targets)) or (placing and any(t > self.opening for t in targets))
        if release and (len(steps) != 1 or poses or steps[0]["gripper_opening"] <= self.opening):
            raise ValueError("Release in place with one opening step, then inspect before withdrawing.")
        if self.needs_retention_check:
            sequence.check_retention(args, self.opening)
        if poses:
            preview = RobotToolCall(f"preview-{motion.call_id}", "preview_pose",
                                    {"poses": [{"pose": pose} for pose in poses]})
            result, = await super().execute([preview], expected_revision=expected_revision,
                                             expected_revisions=expected_revisions)
            if result.halt or result.interrupted:
                return [replace(result, call=c) for c in calls]
            if result.is_error:
                raise ValueError(f"Pose preview failed: {result.text}")
            sequence.check_preview(result.data, len(poses))
            if after_lift:
                await self._check_carry_view(motion.call_id)
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError
        if release and (placing or not self.needs_retention_check or self.carry_hover):
            self._before_release()

    async def execute(self, calls: Sequence[RobotToolCall], wrap=None, *, expected_revision=None,
                      expected_revisions=None) -> list[RobotToolResult]:
        intent = None
        motion = next((c for c in calls if c.name == "action_sequence"), None)
        if motion:
            try:
                refused = await self._check_motion(calls, motion, expected_revision, expected_revisions)
            except ValueError as error:
                reason = f"No part of this batch ran. {error}"
                print(f"[{self.controller_name}] {reason}", flush=True)
                return [RobotToolResult(c, reason, is_error=True, data=None) for c in calls]
            if refused:
                return refused
            if self.demo:
                intent = motion.arguments["intent"].strip()
                self.sequence_number += 1
                self.log.append("intents.jsonl", {"call_id": motion.call_id, "subgoal": self.forced_subgoal,
                                                  "intent": intent, "steps": motion.arguments["steps"]})
                print(f"[astra] intent: {intent}", flush=True)
        subgoals: dict[str, str | None] = {}
        spans: dict[str, tuple[int, int]] = {}  # call_id -> (start, end) of that call alone
        stripped = []
        for call in calls:
            if call.name == "action_sequence" and isinstance(call.arguments, Mapping):
                args = dict(call.arguments)
                subgoals[call.call_id] = args.pop("subgoal", None)
                args.pop("held_evidence", None)
                if self.demo:
                    args.pop("intent")
                call = replace(call, arguments=args)
            stripped.append(call)

        inner = wrap or self.call_directly

        async def timed(call, execute):
            started = time.time_ns()
            try:
                return await inner(call, execute)
            finally:
                spans[call.call_id] = (started, time.time_ns())

        local = {}
        for i, call in enumerate(stripped):
            if call.name == locate_tool.NAME:
                local[i] = await timed(call, lambda c=call: self.locate(c))
        others = [c for c in stripped if c.name != locate_tool.NAME]
        robot_results = iter(await super().execute(others, timed, expected_revision=expected_revision,
                                                   expected_revisions=expected_revisions) if others else [])
        ordered = [local[i] if i in local else next(robot_results) for i in range(len(calls))]
        now = time.time_ns()
        for result in ordered:
            started, finished = spans.get(result.call.call_id, (now, now))
            own = subgoals.get(result.call.call_id)
            label = self.forced_subgoal if (self.forced_subgoal and result.call.call_id in subgoals) else own
            data = result.data
            if self.forced_subgoal and result.call.name == "action_sequence":
                data = {"result": result.data, "astra_subgoal": own, "corrective_demo": self.demo}
                if self.demo:
                    data.update(intent=intent, call_id=result.call.call_id, sequence=self.sequence_number,
                                demo_started_ns=self.demo_started_ns)
            arguments = result.call.arguments
            if result.call.name == "action_sequence" and "held_evidence" in motion.arguments:
                arguments = {**arguments, "held_evidence": motion.arguments["held_evidence"]}
            action = dict(name=result.call.name, subgoal=label, started_ns=started, finished_ns=finished,
                          text=result.text, is_error=result.is_error, arguments=arguments,
                          data=data, controller=self.controller_name)
            self.log.action(**action)
            if result.call.name == "action_sequence" and isinstance(result.data, dict) and result.data.get("steps"):
                test_lift = self.grasp is not None and any("goal" in s for s in arguments["steps"])
                self.fresh_after_ns = finished + (LIFT_SETTLE_NS if test_lift else SETTLE_NS)
                self.stand_view = None
                if not result.is_error:
                    self.needs_retention_check = False
                    if any("gripper_opening" in step for step in arguments["steps"]):
                        if self.withdrawal and not (result.halt or result.interrupted):
                            self.release_completed = True
                        self.grasp = sequence.after_gripper(result, self.opening)
                        self.wrist_at_close = None
                        self.carry_hover = None
            if self.demo and result.call.name == "action_sequence" and self.on_sequence:
                self.on_sequence(action)
        return ordered


class AstraController:
    def __init__(self, model: str = MODEL, effort: str | None = None, *, name: str = "astra",
                 label_with_goal: bool = False, demo: bool = False,
                 on_sequence: Callable[[dict], None] | None = None) -> None:
        """name tags everything this controller does ("reset" for scene resets, excluded from training).
        label_with_goal labels every sequence with the attempt's goal (a demo of one sub-goal)."""
        self.model, self.effort, self.name = model, effort, name
        self.label_with_goal = label_with_goal or demo
        self.demo, self.on_sequence = demo, on_sequence

    async def attempt(self, session: Session, goal: str, max_seconds: float | None = None) -> AttemptResult:
        """Astra works toward `goal` until it calls finish, a fault stops it, or time runs out.
        Never raises for a failed attempt: errors come back as stopped_by="error"."""
        started_ns = time.time_ns()
        budget = load().astra_max_seconds if max_seconds is None else max_seconds
        report, stopped_by, turn = "", "finished", 0
        details = {"model": self.model}
        if self.demo:
            details.update(demo_started_ns=started_ns, sequences=0)
        try:
            if not math.isfinite(budget) or budget <= 0:
                raise ValueError("Astra time limit must be finite and positive")
            deadline = time.monotonic() + budget
            report, stopped_by, turn = await self._run(session, goal, deadline, details)
        except StationFault as error:
            report, stopped_by = f"Station fault: {error}", "fault"
        except TimeoutError:
            if time.monotonic() < deadline:
                report, stopped_by = "Astra request timed out", "error"
            else:
                report, stopped_by = "Astra time budget exhausted", "time_limit"
        except Exception as error:
            report, stopped_by = f"{type(error).__name__}: {error}", "error"
        print(f"[{self.name}] {report}", flush=True)
        return AttemptResult(self.name, goal, started_ns, time.time_ns(), report, stopped_by,
                             {"turns": turn, **details})

    async def _run(self, session: Session, goal: str, deadline: float, details: dict) -> tuple[str, str, int]:
        from openai import AsyncOpenAI
        from hebbian_rua.client.llm.openai import OpenAIRobotTools

        robot, log = session.robot, session.log
        tools = AstraTools(session.station, session.lease, session.arm, robot.cameras).map_tools(
            filter_sequence_actions(lambda action: action != "joints"))
        tools.log, tools.camera_model, tools.controller_name = log, robot.camera_model, self.name
        tools.forced_subgoal = goal if self.label_with_goal else None
        tools.demo = self.demo
        tools.trial_outcome = session.outcome
        tools.deadline = deadline
        tools.demo_started_ns = details.get("demo_started_ns")
        tools.on_sequence = self.on_sequence
        instructions = (rua_agent.REFERENCE_INSTRUCTIONS + "Robot context: " + json.dumps(await tools.context())
                        + (INSTRUCTIONS + height_hints() if robot.camera_model else ""))
        adapter = OpenAIRobotTools(tools)
        pending: list = [{"role": "user", "content": goal}]
        if self.demo:
            instructions += (
                " Demonstrate only the assigned sub-goal. Before each action_sequence declare its "
                "observable intended outcome in `intent`. It can be an intermediate step. Send at most "
                "one sequence per turn. Inspect the fresh views and robot results after each sequence, "
                "correct mistakes as needed and call finish when the sub-goal is achieved or you "
                "cannot safely proceed.")
        elif robot.camera_model:
            instructions += SUBGOAL_INSTRUCTIONS
        offset = session.outcome.get("astra_turns", 0)
        previous_id, revisions = None, None
        cache_key = f"autotune-{uuid4()}"  # one key per attempt, so later turns reuse the cached prefix
        reasoning = {"summary": "auto", **({"effort": self.effort} if self.effort else {})}
        async with AsyncOpenAI(api_key=openai_api_key()) as client:
            for turn in count(1):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return "Astra time budget exhausted", "time_limit", turn - 1
                async with asyncio.timeout(remaining):
                    if revisions is None or await tools.observation_is_stale(revisions):
                        observation = await adapter.observe(wait_for_recovery=True)
                        pending.append(observation.message)
                        revisions = observation.revisions
                    log.save_request(offset + turn, instructions if turn == 1 else None, pending)
                    session.outcome["astra_turns"] = offset + turn
                    t = time.time()
                    response = await client.responses.create(
                        model=self.model, instructions=instructions, tools=adapter.tools, input=pending,
                        previous_response_id=previous_id, store=True, prompt_cache_key=cache_key, reasoning=reasoning)
                    log.save_response(offset + turn, response, time.time() - t)
                    details["turns"] = turn
                # Never start a late sequence or cancel an admitted RUA motion mid-command.
                if time.monotonic() >= deadline:
                    return "Astra time budget exhausted", "time_limit", turn
                result = await adapter.execute(response, expected_revisions=revisions, include_model_output=False)
                if self.demo:
                    details["sequences"] = tools.sequence_number
                previous_id, pending = response.id, result.messages
                session.outcome["last_response_id"] = response.id
                if tools.finish_reason is not None:
                    return tools.finish_reason, "finished", turn  # Astra's own claim; the verifier judges
                if rua_agent.must_stop_after_tools(result.results) or not result.results:
                    return response.output_text or "stopped after a fault or an uncertain outcome", "fault", turn
                revisions = rua_agent.next_observation_revisions(revisions, result.results)
                # The native observe result lacks capture timestamps. Pair pixels with
                # measured state through capture() before accepting another lookup.
                if any(r.observed_revisions is not None for r in result.results):
                    revisions = None
