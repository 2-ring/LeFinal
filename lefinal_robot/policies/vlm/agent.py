"""RUA's reference robot-use agent tools, vendored.

Source: Hebbian-Robotics/rua, examples/python/agent_quickstart.py at commit 84f219a
(the commit pinned to hebbian-rua 0.1.11). MIT License, Copyright (c) 2026 Hebbian Robotics;
the full licence text is in licenses/RUA-LICENSE.

Kept: the agent's plan/notes/finish tools, safety stops after faults or uncertain outcomes,
and stale-observation handling. Removed: OpenTelemetry tracing and model-input capture
(lefinal_robot.robot.recording.runlog records everything instead), and the CLI and provider loops.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from hebbian_rua import RobotToolCall, RobotToolResult, RobotTools, RobotToolSpec
from hebbian_rua.client.contract.station_api import (
    ActionSequenceRecord,
    ActionSequenceStopped,
    ArmMode,
    CommandOutcomeUnknown,
    CommandRefused,
    ExecutionAuthorityLost,
    RejectionReason,
    RuntimeFailure,
    UncertainAdmission,
)
from hebbian_rua.client.llm.robot_tools import CallWrapper, CapturedObservation
from hebbian_rua.client.station_types import LeaseLost


class FinishArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str


UPDATE_PLAN_TOOL = "update_plan"
UPDATE_NOTES_TOOL = "update_notes"
MEMORY_TOOLS = frozenset({UPDATE_PLAN_TOOL, UPDATE_NOTES_TOOL})


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    status: Literal["pending", "active", "done", "failed"]


class UpdatePlanArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    steps: list[PlanStep]
    note: str | None = None

    @model_validator(mode="after")
    def limit_active_steps(self) -> "UpdatePlanArguments":
        if sum(step.status == "active" for step in self.steps) > 1:
            raise ValueError("A plan may have at most one active step")
        return self


class UpdateNotesArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    notes: list[str]


def recoverable_refusal(data: object) -> bool:
    if not isinstance(data, dict) or data.get("status") != "refused":
        return False
    try:
        refusal = CommandRefused.model_validate(data)
    except ValidationError:
        return False
    return refusal.reason in {
        RejectionReason.stale_revision,
        RejectionReason.interlocked,
    }


def sequence_outcome_requires_stop(result: RobotToolResult) -> bool:
    if (
        result.call.name != "action_sequence"
        or not result.is_error
        or not isinstance(result.data, dict)
        or result.data.get("status") == "refused"
    ):
        return False
    try:
        sequence = ActionSequenceRecord.model_validate(result.data)
    except ValidationError:
        return True
    return (
        isinstance(sequence.phase, ActionSequenceStopped)
        and isinstance(
            sequence.phase.failure,
            (UncertainAdmission, RuntimeFailure, ExecutionAuthorityLost),
        )
    ) or any(
        isinstance(arm.record.phase, CommandOutcomeUnknown)
        for step in sequence.steps
        for arm in step
    )


def must_stop_after_tools(results: Sequence[RobotToolResult]) -> bool:
    # INVARIANT: A refusal confirms this command never ran. An interruption
    # without that evidence can leave the executed motion uncertain.
    return any(
        result.halt
        or (result.interrupted and not recoverable_refusal(result.data))
        or sequence_outcome_requires_stop(result)
        for result in results
    )


def needs_live_observation(call: RobotToolCall) -> bool:
    if call.name in MEMORY_TOOLS or call.name == "preview_pose":
        return False
    return not (
        call.name == "observe"
        and isinstance(call.arguments, dict)
        and call.arguments.get("source") == "last_sequence"
    )


def next_observation_revisions(
    previous: Mapping[str, int], results: Sequence[RobotToolResult]
) -> Mapping[str, int] | None:
    if any(recoverable_refusal(result.data) for result in results):
        return None
    live_results = [result for result in results if needs_live_observation(result.call)]
    if not live_results:
        return previous
    # CONSTRAINT: A live observe in a concurrent motion batch can precede motion.
    if len(live_results) == 1 and live_results[0].call.name == "observe":
        return live_results[0].observed_revisions
    return None


class AgentRobotTools(RobotTools):
    finish_reason: str | None = None
    plan: UpdatePlanArguments | None = None
    notes: tuple[str, ...] = ()

    @property
    def tools(self) -> list[RobotToolSpec]:
        return [
            *super().tools,
            RobotToolSpec(
                name=UPDATE_PLAN_TOOL,
                description=(
                    "Replace the current task plan. Each step has text and status "
                    "(pending, active, done, failed). The plan appears in observations."
                ),
                parameters_schema=UpdatePlanArguments.model_json_schema(),
            ),
            RobotToolSpec(
                name=UPDATE_NOTES_TOOL,
                description=(
                    "Replace this run's notes. Pass the complete list to keep. "
                    "The notes appear with the plan in observations."
                ),
                parameters_schema=UpdateNotesArguments.model_json_schema(),
            ),
            RobotToolSpec(
                name="finish",
                description="End the run and report the task outcome. Call alone.",
                parameters_schema=FinishArguments.model_json_schema(),
            ),
        ]

    def memory_lines(self) -> list[str]:
        lines: list[str] = []
        if self.plan is not None:
            lines.append("Current plan:")
            lines.extend(
                f"{index}. [{step.status}] {' '.join(step.text.splitlines())}"
                for index, step in enumerate(self.plan.steps, start=1)
            )
        if self.notes:
            lines.append("Notes:")
            lines.extend(f"- {' '.join(note.splitlines())}" for note in self.notes)
        return lines

    async def capture(
        self,
        note: str = "",
        extra_lines: Sequence[str] = (),
        *,
        wait_milliseconds: int | None = None,
    ) -> CapturedObservation:
        return await super().capture(
            note,
            (*self.memory_lines(), *extra_lines),
            wait_milliseconds=wait_milliseconds,
        )

    async def observation_is_stale(self, revisions: Mapping[str, int]) -> bool:
        if self.station.lease_lost.is_set():
            raise LeaseLost
        arm = await self.station.arm(self.arm).state()
        return arm.revision != revisions.get(self.arm) or arm.mode in {
            ArmMode.disconnected,
            ArmMode.reconnected,
            ArmMode.faulted,
            ArmMode.disabled,
        }

    async def apply_memory_update(self, call: RobotToolCall) -> RobotToolResult:
        try:
            if call.name == UPDATE_PLAN_TOOL:
                self.plan = UpdatePlanArguments.model_validate(call.arguments)
            else:
                self.notes = tuple(
                    UpdateNotesArguments.model_validate(call.arguments).notes
                )
        except ValidationError as error:
            return RobotToolResult(call, str(error), is_error=True, data=str(error))
        return RobotToolResult(call, "ok", is_error=False, data="ok")

    async def call_directly(
        self, call: RobotToolCall, execute: Callable[[], Awaitable[RobotToolResult]]
    ) -> RobotToolResult:
        return await execute()

    async def execute(
        self,
        calls: Sequence[RobotToolCall],
        wrap: CallWrapper | None = None,
        *,
        expected_revision: int | None = None,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> list[RobotToolResult]:
        if (
            calls
            and expected_revisions is not None
            and await self.observation_is_stale(expected_revisions)
        ):
            detail = (
                "The arm changed before this batch ran. "
                "Re-evaluate from the fresh observation."
            )
            return [
                RobotToolResult(
                    call,
                    detail,
                    is_error=True,
                    interrupted=True,
                    data=CommandRefused(
                        reason=RejectionReason.stale_revision,
                        detail=detail,
                    ).model_dump(mode="json"),
                )
                for call in calls
            ]
        if not any(call.name == "finish" for call in calls):
            wrap_call = wrap or self.call_directly
            results_by_index: dict[int, RobotToolResult] = {}
            robot_calls: list[tuple[int, RobotToolCall]] = []
            # INVARIANT: Apply memory updates in call order before the robot batch.
            for index, call in enumerate(calls):
                if call.name in MEMORY_TOOLS:
                    results_by_index[index] = await wrap_call(
                        call, partial(self.apply_memory_update, call)
                    )
                else:
                    robot_calls.append((index, call))
            robot_results = await super().execute(
                [call for _, call in robot_calls],
                wrap_call,
                expected_revision=expected_revision,
                expected_revisions=expected_revisions,
            )
            memory_lines = self.memory_lines()
            for (index, _), result in zip(robot_calls, robot_results, strict=True):
                if memory_lines and result.observed_revisions is not None:
                    result = replace(
                        result, text="\n".join((*memory_lines, result.text))
                    )
                results_by_index[index] = result
            return [results_by_index[index] for index in range(len(calls))]
        try:
            if len(calls) != 1:
                raise ValueError("Call finish alone; this batch was not executed.")
            arguments = FinishArguments.model_validate(calls[0].arguments)
        except ValueError as error:
            return [
                RobotToolResult(call, str(error), is_error=True, data=str(error))
                for call in calls
            ]
        self.finish_reason = arguments.reason
        return [
            RobotToolResult(
                calls[0],
                arguments.reason,
                is_error=False,
                data={"finished": True, "reason": arguments.reason},
            )
        ]



REFERENCE_INSTRUCTIONS = (
    "Use the robot tools to carry out the task. You are operating in a "
    "supervised development workspace. Operate the configured SO-101 using "
    "Cartesian targets and gripper actions. Pose targets are in the station "
    "world frame. In the standard SO-101 layout, +X is forward, +Y is left "
    "when facing +X, and +Z is up. Camera image directions depend on the camera "
    "pose. Choose the next useful action for the task. Preview "
    "answers a specific feasibility question without moving the arm. The loop "
    "supplies arm state and available camera images after action batches when "
    "the run continues. Observe can supply an additional view or wait for a "
    "scene change. For a limited move, pose_limited.advice, when present, "
    "describes the shortfall, where the arm went, and a reachable alternative. "
    "A stopped_short move settled outside tolerance. Its completion detail "
    "describes the remaining error, which does not identify the cause on its "
    "own. Use the outcome and observations to decide whether to revise the "
    "target or finish. Use update_plan to replace the task plan and update_notes "
    "to replace the run's notes. Both may accompany robot tools in the same turn. "
    "Call finish alone to report the task outcome. "
)
