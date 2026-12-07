"""Astra (gpt-6.2-astra) controls the arm by calling RUA's tools, one sub-goal per sequence.

On top of RUA's reference agent tools (rua_agent.AgentRobotTools):
* locate: Astra points at a pixel in the stand image and gets the robot-frame position from the
  calibrated stand camera, plus the image with that point marked so it can check itself.
* action_sequence gains a required `subgoal`; it is stripped before RUA sees the call and logged
  with the call's start/end time. Those are the training labels.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import count
from uuid import uuid4

from hebbian_rua import RobotToolCall, RobotToolResult, RobotToolSpec, filter_sequence_actions

from autotune.paths import openai_api_key
from autotune.policies.controller import AttemptResult
from autotune.policies.vlm import agent as rua_agent
from autotune.policies.vlm.prompts import INSTRUCTIONS, SUBGOAL_SCHEMA
from autotune.policies.vlm.tools import locate as locate_tool
from autotune.robot.recording.runlog import RunLog
from autotune.robot.robot import Session
from autotune.robot.sensing.camera_model import CameraModel

MODEL = "gpt-6.2-astra"


def with_subgoal(spec: RobotToolSpec) -> RobotToolSpec:
    schema = json.loads(json.dumps(spec.parameters_schema))
    schema.setdefault("properties", {})["subgoal"] = SUBGOAL_SCHEMA
    schema["required"] = [*schema.get("required", []), "subgoal"]
    return replace(spec, parameters_schema=schema, description=spec.description + (
        " Every call must state its sub-goal in `subgoal`. Put all the steps for one sub-goal in one "
        "call (e.g. approach, descend, close and lift for a grasp)."))


class AstraTools(rua_agent.AgentRobotTools):
    camera_model: CameraModel | None = None
    log: RunLog | None = None
    controller_name: str = "astra"  # tag on every logged action ("reset" for scene resets)
    forced_subgoal: str | None = None  # if set, every sequence is labelled with this (Astra's own wording kept in data)

    @property
    def tools(self) -> list[RobotToolSpec]:
        specs = [with_subgoal(s) if s.name == "action_sequence" else s for s in super().tools]
        return specs + ([locate_tool.SPEC] if self.camera_model is not None else [])

    async def locate(self, call: RobotToolCall) -> RobotToolResult:
        return await locate_tool.locate(self.station, self.camera_model, self.log.last_stand_size, call)

    async def execute(self, calls: Sequence[RobotToolCall], wrap=None, *, expected_revision=None,
                      expected_revisions=None) -> list[RobotToolResult]:
        subgoals: dict[str, str | None] = {}
        spans: dict[str, tuple[int, int]] = {}  # call_id -> (start, end) of that call alone
        stripped = []
        for call in calls:
            if call.name == "action_sequence" and isinstance(call.arguments, Mapping):
                args = dict(call.arguments)
                subgoals[call.call_id] = args.pop("subgoal", None)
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
            data = {"result": result.data, "astra_subgoal": own} if self.forced_subgoal and own else result.data
            self.log.action(name=result.call.name, subgoal=label, started_ns=started, finished_ns=finished,
                            text=result.text, is_error=result.is_error, arguments=result.call.arguments,
                            data=data, controller=self.controller_name)
        return ordered


class AstraController:
    def __init__(self, model: str = MODEL, effort: str | None = None, max_turns: int = 60, name: str = "astra",
                 label_with_goal: bool = False) -> None:
        """name tags everything this controller does ("reset" for scene resets, excluded from training).
        label_with_goal labels every sequence with the attempt's goal (a demo of one sub-goal)."""
        self.model, self.effort, self.max_turns, self.name = model, effort, max_turns, name
        self.label_with_goal = label_with_goal

    async def attempt(self, session: Session, goal: str, max_seconds: float | None = None) -> AttemptResult:
        """Astra works toward `goal` until it calls finish, a fault stops it, or the bounds run out.
        Never raises for a failed attempt: errors come back as stopped_by="error"."""
        started_ns = time.time_ns()
        deadline = None if max_seconds is None else time.monotonic() + max_seconds
        report, stopped_by, turn = "", "finished", 0
        try:
            report, stopped_by, turn = await self._run(session, goal, deadline)
        except Exception as error:
            report, stopped_by = f"{type(error).__name__}: {error}", "error"
        print(f"[{self.name}] {report}", flush=True)
        return AttemptResult(self.name, goal, started_ns, time.time_ns(), report, stopped_by,
                             {"turns": turn, "model": self.model})

    async def _run(self, session: Session, goal: str, deadline: float | None) -> tuple[str, str, int]:
        from openai import AsyncOpenAI
        from hebbian_rua.client.llm.openai import OpenAIRobotTools

        robot, log = session.robot, session.log
        tools = AstraTools(session.station, session.lease, session.arm, robot.cameras).map_tools(
            filter_sequence_actions(lambda action: action != "joints"))
        tools.log, tools.camera_model, tools.controller_name = log, robot.camera_model, self.name
        tools.forced_subgoal = goal if self.label_with_goal else None
        instructions = (rua_agent.REFERENCE_INSTRUCTIONS + "Robot context: " + json.dumps(await tools.context())
                        + (INSTRUCTIONS if robot.camera_model else ""))
        adapter = OpenAIRobotTools(tools)
        pending: list = [{"role": "user", "content": goal}]
        previous_id, revisions = None, None
        cache_key = f"autotune-{uuid4()}"  # one key per attempt, so later turns reuse the cached prefix
        reasoning = {"summary": "auto", **({"effort": self.effort} if self.effort else {})}
        async with AsyncOpenAI(api_key=openai_api_key()) as client:
            for turn in count(1):
                if turn > self.max_turns or (deadline is not None and time.monotonic() > deadline):
                    return f"stopped at the limit ({turn - 1} turns)", "time_limit", turn - 1
                if revisions is None or await tools.observation_is_stale(revisions):
                    observation = await adapter.observe(wait_for_recovery=True)
                    pending.append(observation.message)
                    revisions = observation.revisions
                log.save_request(turn, instructions if turn == 1 else None, pending)
                t = time.time()
                response = await client.responses.create(
                    model=self.model, instructions=instructions, tools=adapter.tools, input=pending,
                    previous_response_id=previous_id, store=True, prompt_cache_key=cache_key, reasoning=reasoning)
                log.save_response(turn, response, time.time() - t)
                result = await adapter.execute(response, expected_revisions=revisions, include_model_output=False)
                previous_id, pending = response.id, result.messages
                session.outcome.update(astra_turns=turn, last_response_id=response.id)
                if tools.finish_reason is not None:
                    return tools.finish_reason, "finished", turn  # Astra's own claim; the verifier judges
                if rua_agent.must_stop_after_tools(result.results) or not result.results:
                    return response.output_text or "stopped after a fault or an uncertain outcome", "fault", turn
                revisions = rua_agent.next_observation_revisions(revisions, result.results)
