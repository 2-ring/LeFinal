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

import cv2
import numpy as np
from hebbian_rua import RobotToolCall, RobotToolResult, RobotToolSpec, filter_sequence_actions

from lefinal_robot import rua_agent
from lefinal_robot.camera_model import CameraModel
from lefinal_robot.controllers import AttemptResult
from lefinal_robot.paths import openai_api_key
from lefinal_robot.robot import Session
from lefinal_robot.runlog import RunLog

MODEL = "gpt-6.2-astra"
LOCATE = "locate"

LOCATE_SPEC = RobotToolSpec(
    name=LOCATE,
    description=(
        "Find where a point you see in the stand camera image is in the robot world frame, given how "
        "high above the table that point is. Give the pixel (x_px from the left edge, y_px from the top "
        "edge) in the most recent stand image you received, and height_m: how far that pixel's point is "
        "above the table (0 if you point at where an object meets the table; the object's height if you "
        "point at the centre of its top face). Returns the world position (metres) from the calibrated "
        "stand camera and the stand image with your point marked so you can check you pointed at the "
        "right place. Use it before moving to an object, then refine with the wrist camera."),
    parameters_schema={
        "type": "object", "additionalProperties": False, "required": ["x_px", "y_px", "height_m"],
        "properties": {
            "x_px": {"type": "number", "description": "Pixel column in the latest stand image"},
            "y_px": {"type": "number", "description": "Pixel row in the latest stand image"},
            "height_m": {"type": "number", "description": "Height of that point above the table, metres"},
            "label": {"type": "string", "description": "What you are pointing at"},
        }},
)

SUBGOAL_SCHEMA = {
    "type": "string",
    "description": ("The one sub-goal this sequence achieves, as a short imperative, e.g. 'move the open "
                    "gripper above the purple block', 'grasp the purple block', 'place the purple block on "
                    "the green plate'. Reuse the same wording for the same kind of sub-goal. These become "
                    "training labels."),
}

INSTRUCTIONS = (
    " Grounding: the stand camera is calibrated to the robot frame. To find an object, point at it in "
    "the stand image and call locate; do not estimate distances by eye. Check the marked image it "
    "returns. Then move above the object and use the wrist camera, which looks along the gripper, for "
    "the final alignment before grasping. A set_gripper result that stops short of the target means the "
    "jaws closed on something; reaching the closed target means they closed on nothing."
    " Sub-goals: decide the next sub-goal, then achieve it with one action_sequence containing all its "
    "steps (not one move per turn), naming it in `subgoal`. After each sequence, check from the "
    "observation whether that sub-goal succeeded before choosing the next one."
    " Clearance: the planner only avoids the table plane, not objects on it. Travel and carry at least "
    "12 cm above the table and anything on it (plates, bins, other objects), and descend only once "
    "directly above the target."
)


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

    @property
    def tools(self) -> list[RobotToolSpec]:
        specs = [with_subgoal(s) if s.name == "action_sequence" else s for s in super().tools]
        return specs + ([LOCATE_SPEC] if self.camera_model is not None else [])

    async def locate(self, call: RobotToolCall) -> RobotToolResult:
        try:
            args = dict(call.arguments) if isinstance(call.arguments, Mapping) else {}
            u, v, height = float(args["x_px"]), float(args["y_px"]), float(args["height_m"])
            model = self.camera_model
            seen_w, seen_h = self.log.last_stand_size or (model.width, model.height)
            point = model.pixel_to_plane(u * model.width / seen_w, v * model.height / seen_h, height)
            frame = await self.station.camera_jpeg("stand")
            jpeg = frame if isinstance(frame, (bytes, bytearray)) else frame.jpeg
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            centre = (round(u * image.shape[1] / seen_w), round(v * image.shape[0] / seen_h))
            cv2.drawMarker(image, centre, (0, 0, 255), cv2.MARKER_CROSS, 40, 2)
            cv2.circle(image, centre, 14, (0, 0, 255), 2)
            marked = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            text = (f"{args.get('label', 'point')}: world x={point[0]:.3f} m, y={point[1]:.3f} m, z={point[2]:.3f} m "
                    f"(calibration median error {100 * model.holdout_error_m:.1f} cm). The stand image below marks "
                    f"the pixel you gave with a red cross; if it is not on the intended point, call again.")
            data = {"x": point[0], "y": point[1], "z": point[2], "pixel": [u, v], "height_m": height}
            return RobotToolResult(call, text, is_error=False, data=data, cameras={"stand_marked": marked})
        except Exception as error:
            return RobotToolResult(call, f"locate failed: {error}", is_error=True, data=str(error))

    async def execute(self, calls: Sequence[RobotToolCall], wrap=None, *, expected_revision=None,
                      expected_revisions=None) -> list[RobotToolResult]:
        started_ns = time.time_ns()
        subgoals: dict[str, str | None] = {}
        stripped = []
        for call in calls:
            if call.name == "action_sequence" and isinstance(call.arguments, Mapping):
                args = dict(call.arguments)
                subgoals[call.call_id] = args.pop("subgoal", None)
                call = replace(call, arguments=args)
            stripped.append(call)
        local = {i: await self.locate(c) for i, c in enumerate(stripped) if c.name == LOCATE}
        others = [c for c in stripped if c.name != LOCATE]
        robot_results = iter(await super().execute(others, wrap, expected_revision=expected_revision,
                                                   expected_revisions=expected_revisions) if others else [])
        ordered = [local[i] if i in local else next(robot_results) for i in range(len(calls))]
        finished_ns = time.time_ns()
        for result in ordered:
            self.log.action(name=result.call.name, subgoal=subgoals.get(result.call.call_id), started_ns=started_ns,
                            finished_ns=finished_ns, text=result.text, is_error=result.is_error,
                            arguments=result.call.arguments, data=result.data, controller="astra")
        return ordered


class AstraController:
    name = "astra"

    def __init__(self, model: str = MODEL, effort: str | None = None, max_turns: int = 60) -> None:
        self.model, self.effort, self.max_turns = model, effort, max_turns

    async def attempt(self, session: Session, goal: str, max_seconds: float | None = None) -> AttemptResult:
        """Astra works toward `goal` until it calls finish, a fault stops it, or the bounds run out."""
        from openai import AsyncOpenAI
        from hebbian_rua.client.llm.openai import OpenAIRobotTools

        robot, log = session.robot, session.log
        tools = AstraTools(session.station, session.lease, session.arm, robot.cameras).map_tools(
            filter_sequence_actions(lambda action: action != "joints"))
        tools.log, tools.camera_model = log, robot.camera_model
        instructions = (rua_agent.REFERENCE_INSTRUCTIONS + "Robot context: " + json.dumps(await tools.context())
                        + (INSTRUCTIONS if robot.camera_model else ""))
        adapter = OpenAIRobotTools(tools)
        pending: list = [{"role": "user", "content": goal}]
        previous_id, revisions, report, stopped_by = None, None, "", "finished"
        started_ns = time.time_ns()
        deadline = time.monotonic() + max_seconds if max_seconds else None
        reasoning = {"summary": "auto", **({"effort": self.effort} if self.effort else {})}
        async with AsyncOpenAI(api_key=openai_api_key()) as client:
            for turn in count(1):
                if turn > self.max_turns or (deadline and time.monotonic() > deadline):
                    report = f"stopped at the limit ({turn - 1} turns)"
                    stopped_by = "time_limit"
                    break
                if revisions is None or await tools.observation_is_stale(revisions):
                    observation = await adapter.observe(wait_for_recovery=True)
                    pending.append(observation.message)
                    revisions = observation.revisions
                log.save_request(turn, instructions if turn == 1 else None, pending)
                t = time.time()
                response = await client.responses.create(
                    model=self.model, instructions=instructions, tools=adapter.tools, input=pending,
                    previous_response_id=previous_id, store=True, prompt_cache_key=f"lefinal-{uuid4()}"
                    if previous_id is None else None, reasoning=reasoning)
                log.save_response(turn, response, time.time() - t)
                result = await adapter.execute(response, expected_revisions=revisions, include_model_output=False)
                previous_id, pending = response.id, result.messages
                session.outcome.update(astra_turns=turn, last_response_id=response.id)
                if tools.finish_reason is not None:
                    report = tools.finish_reason  # Astra's own claim; the verifier judges
                    break
                if rua_agent.must_stop_after_tools(result.results) or not result.results:
                    report = response.output_text or "stopped after a fault or an uncertain outcome"
                    stopped_by = "fault"
                    break
                revisions = rua_agent.next_observation_revisions(revisions, result.results)
        print(report, flush=True)
        return AttemptResult(self.name, goal, started_ns, time.time_ns(), report, stopped_by,
                             {"turns": turn, "model": self.model})
