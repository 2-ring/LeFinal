"""Did a sub-goal succeed? A vision-language judge over before/after camera views.

    verdict = verify("grasp the purple block", before_images, after_images, robot_result="stopped short")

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
PROMPT = """You are verifying one step of a robot manipulation episode (SO-101 arm, parallel gripper).
{task_line}The step's sub-goal was: "{subgoal}"
Robot-reported result of the step: {robot_result}
{checks_line}Images: {cameras} BEFORE the step, then the same cameras AFTER it.
Answer in JSON with keys:
  "success": true or false, whether the sub-goal was achieved,
  "evidence": one sentence on what in the images shows it,
  "scene_effect": one sentence on what changed in the scene other than the arm (e.g. "block nudged ~2 cm left", "none").
"""


@dataclass
class Verdict:
    success: bool | None
    evidence: str = ""
    scene_effect: str = ""
    error: str | None = None
    source: str = "vlm"              # "vlm", or "geometry" when a geometric check decided (judging.geometry)
    geometry: dict | None = None     # the geometric check's measurements, when one applied
    vlm: dict | None = None          # the VLM verdict, kept when geometry decided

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
            "detail": "low"}


PhysicalCheck = Callable[[dict, dict, str], "str | None"]


def verify(subgoal: str, before: dict[str, np.ndarray | bytes], after: dict[str, np.ndarray | bytes], *,
           robot_result: str = "no detail", task: str | None = None, checks: Sequence[PhysicalCheck] = (),
           model: str = MODEL) -> Verdict:
    cameras = [c for c in before if c in after]
    if not cameras:
        return Verdict(None, error="no camera present before and after")
    findings = [f for f in (check(before, after, robot_result) for check in checks) if f]
    prompt = PROMPT.format(task_line=f"The overall task was: {task}\n" if task else "", subgoal=subgoal,
                           robot_result=robot_result, cameras=" and ".join(cameras),
                           checks_line="".join(f"Physical check: {f}\n" for f in findings))
    content = [{"type": "input_text", "text": prompt}]
    content += [_jpeg_part(before[c]) for c in cameras] + [_jpeg_part(after[c]) for c in cameras]
    try:
        response = _client().responses.create(model=model, reasoning={"effort": "low"}, store=False,
                                               text={"format": {"type": "json_object"}},
                                               input=[{"role": "user", "content": content}])
        return parse_verdict(response.output_text)
    except Exception as error:  # a failed judgement is "unknown", never a success
        return Verdict(None, error=f"{type(error).__name__}: {error}")
