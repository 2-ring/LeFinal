"""Did a sub-goal succeed? A vision-language judge over before/after camera views.

    verdict = verify("grasp the purple block", before_images, after_images, robot_result="stopped short")

The VLM decides success; geometric measurements are passed to it as evidence, never as the verdict.
Images are {camera: BGR array or JPEG bytes}. Used live (loop.attempt, to decide VLA retry vs
Astra takeover) and offline (learning.data.label, from recorded frames). The robot's own report
(e.g. the gripper stopping short of closed) is passed as evidence, and so is anything returned by
`checks`: physical checks called as check(before, after, robot_result) -> str | None.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import cache

import cv2
import numpy as np

from autotune.paths import openai_api_key

MODEL = "gpt-6.2-astra"
PROMPT = """You are judging one step of a robot manipulation episode (SO-101 arm with a parallel gripper).
{task_line}The step's sub-goal: "{subgoal}"
What counts as success: {criteria}
Robot-reported result of the step: {robot_result}
{evidence}Images, in order: {image_list}.
The wrist camera looks along the gripper; the stand camera sees the whole table.
{question}
Answer in JSON with keys:
  "success": true or false,
  "evidence": one sentence on what in the images (and measurements) decided it,
  "scene_effect": one sentence on what changed in the scene other than the arm (e.g. "block nudged ~2 cm left", "none").
"""

CRITERIA = {
    "above": "the OPEN gripper is directly above the {obj}: in the wrist view the {obj} is centred between the "
             "jaws, and in the stand view the gripper is over it, not touching it, with some clearance above it.",
    "grasp": "the {obj} is held between the gripper jaws and has been lifted clear of the table.",
    "lift": "the {obj} is held between the gripper jaws and raised well above where it started (several cm).",
    "place": "the {obj} rests {prep} the {target} and the gripper has let go of it.",
    "place_at": "the {obj} rests on the table at the requested position and the gripper has let go of it.",
}
GENERIC = "the sub-goal as written is achieved."
QUESTION = {"after": "Was the sub-goal achieved by the end of the step (the AFTER views)?",
            "now": "Has the sub-goal been achieved NOW (the NOW views)? Answer true only if it holds right now."}


def criteria(subgoal: str) -> str:
    """The success definition for a vocabulary sub-goal (generic for anything else)."""
    from autotune.loop.vocabulary import parse

    goal = parse(subgoal)
    if goal is None or goal.kind not in CRITERIA:
        return GENERIC
    return CRITERIA[goal.kind].format(obj=goal.obj, target=goal.target, prep=goal.preposition or "on")


@dataclass
class Verdict:
    success: bool | None
    evidence: str = ""
    scene_effect: str = ""
    error: str | None = None
    source: str = "vlm"              # who decided: always the VLM; geometry is evidence only
    geometry: dict | None = None     # the geometric measurements shown to the VLM, if any
    vlm: dict | None = None          # an earlier VLM verdict this one replaces, if any
    usage: dict | None = None        # the judge call's token usage, for cost accounting

    def to_dict(self) -> dict:
        return asdict(self)


def parse_verdict(text: str) -> Verdict:
    """The judge's JSON -> Verdict. Only a real JSON boolean counts as success/failure."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return Verdict(None, error=f"unparseable verdict: {str(text)[:200]}")
    if not isinstance(data, dict):
        return Verdict(None, error=f"verdict is not an object: {str(text)[:200]}")
    success = data.get("success")
    return Verdict(success if isinstance(success, bool) else None, str(data.get("evidence", "")),
                   str(data.get("scene_effect", "")),
                   None if isinstance(success, bool) else f"success is not a boolean: {success!r}")


@cache
def _client():
    from openai import OpenAI
    return OpenAI(api_key=openai_api_key())


def _jpeg_part(image) -> dict:
    jpeg = image if isinstance(image, (bytes, bytearray)) else cv2.imencode(".jpg", image)[1].tobytes()
    return {"type": "input_image", "image_url": f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}",
            "detail": "high"}


PhysicalCheck = Callable[[dict, dict, str], "str | None"]


def verify(subgoal: str, before: dict[str, np.ndarray | bytes], after: dict[str, np.ndarray | bytes], *,
           robot_result: str = "no detail", task: str | None = None, checks: Sequence[PhysicalCheck] = (),
           evidence: Sequence[str] = (), moment: str = "after", model: str = MODEL) -> Verdict:
    """The VLM decides. `evidence` (e.g. judging.geometry measurements) and `checks` findings are shown
    to it as measurements; moment="now" asks about a live (NOW) view instead of the end of the step."""
    cameras = [c for c in before if c in after]
    if not cameras:
        return Verdict(None, error="no camera present before and after")
    findings = [*evidence, *(f for f in (check(before, after, robot_result) for check in checks) if f)]
    label = "AFTER" if moment == "after" else "NOW"
    evidence_text = ("Measurements (geometry from the calibrated stand camera and the arm's own pose; "
                     "approximate, may be off by a few cm):\n" + "".join(f"  - {f}\n" for f in findings)) if findings else ""
    prompt = PROMPT.format(task_line=f"The overall task: {task}\n" if task else "", subgoal=subgoal,
                           criteria=criteria(subgoal), robot_result=robot_result, evidence=evidence_text,
                           image_list=", ".join([f"BEFORE {c}" for c in cameras] + [f"{label} {c}" for c in cameras]),
                           question=QUESTION.get(moment, QUESTION["after"]))
    content = [{"type": "input_text", "text": prompt}]
    for when, images in (("BEFORE", before), (label, after)):
        for c in cameras:
            content += [{"type": "input_text", "text": f"{when} {c}:"}, _jpeg_part(images[c])]
    try:
        response = _client().responses.create(model=model, reasoning={"effort": "low"}, store=False,
                                               text={"format": {"type": "json_object"}},
                                               input=[{"role": "user", "content": content}])
        verdict = parse_verdict(response.output_text)
        usage = getattr(response, "usage", None)
        verdict.usage = usage.model_dump() if hasattr(usage, "model_dump") else None
        return verdict
    except Exception as error:  # a failed judgement is "unknown", never a success
        return Verdict(None, error=f"{type(error).__name__}: {error}")
