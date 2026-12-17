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
{intent_question}Answer in JSON with keys:
  "success": true or false for the entire sub-goal,
{task_fields}{intent_fields}  "evidence": one sentence on what in the images (and measurements) decided it,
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
    sequence_success: bool | None = None  # the declared intent of this chunk only
    sequence_evidence: str = ""
    intent_checks: list[dict] | None = None
    stop_review: dict | None = None
    object_progress: dict | None = None
    approach_review: dict | None = None
    task_done: bool | None = None
    task_evidence: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _check_intent(verdict: Verdict, checks) -> None:
    """A positive summary cannot override a failed, missing or uncertain requirement."""
    if not isinstance(checks, list) or not checks or any(
        not isinstance(c, dict) or "met" not in c
        or (c["met"] is not None and not isinstance(c["met"], bool))
        or any(not isinstance(c.get(k), str) or not c[k].strip() for k in ("requirement", "evidence"))
        for c in checks
    ):
        verdict.sequence_success = None
        verdict.sequence_evidence = "Missing or malformed intent checks."
        return
    verdict.intent_checks = checks
    failed = next((c for c in checks if c["met"] is False), None)
    unknown = next((c for c in checks if c["met"] is None), None)
    if failed or unknown:
        check = failed or unknown
        verdict.sequence_success = check["met"]
        verdict.sequence_evidence = f"{check['requirement']} — {check['evidence']}"


def parse_verdict(text: str, *, require_intent: bool = False) -> Verdict:
    """The judge's JSON -> Verdict. Only a real JSON boolean counts as success/failure."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return Verdict(None, error=f"unparseable verdict: {str(text)[:200]}")
    if not isinstance(data, dict):
        return Verdict(None, error=f"verdict is not an object: {str(text)[:200]}")
    success = data.get("success")
    sequence = data.get("sequence_success")
    verdict = Verdict(success if isinstance(success, bool) else None, str(data.get("evidence", "")),
                      str(data.get("scene_effect", "")),
                      None if isinstance(success, bool) else f"success is not a boolean: {success!r}",
                      sequence_success=sequence if isinstance(sequence, bool) else None,
                      sequence_evidence=str(data.get("sequence_evidence", "")))
    done, evidence = data.get("task_done"), data.get("task_evidence")
    if isinstance(done, bool) and isinstance(evidence, str) and evidence.strip():
        verdict.task_done, verdict.task_evidence = done, evidence.strip()
    if require_intent or "intent_checks" in data:
        _check_intent(verdict, data.get("intent_checks"))
    if isinstance(data.get("stop_review"), dict):
        verdict.stop_review = data["stop_review"]
    if isinstance(data.get("object_progress"), dict):
        verdict.object_progress = data["object_progress"]
    if isinstance(data.get("approach_review"), dict):
        verdict.approach_review = data["approach_review"]
    return verdict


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
           evidence: Sequence[str] = (), moment: str = "after", model: str = MODEL,
           intent: str | None = None) -> Verdict:
    """The VLM decides. `evidence` (e.g. judging.geometry measurements) and `checks` findings are shown
    to it as measurements; moment="now" asks about a live (NOW) view instead of the end of the step."""
    cameras = [c for c in before if c in after]
    if not cameras:
        return Verdict(None, error="no camera present before and after")
    findings = [*evidence, *(f for f in (check(before, after, robot_result) for check in checks) if f)]
    label = "AFTER" if moment == "after" else "NOW"
    evidence_text = ("Measurements (geometry from the calibrated stand camera and the arm's own pose; "
                     "approximate, may be off by a few cm):\n" + "".join(f"  - {f}\n" for f in findings)) if findings else ""
    intent_question = intent_fields = ""
    if intent:
        intent_question = (
            f"Pre-motion intent for this sequence: {json.dumps(intent)}.\n"
            "Judge the entire physical intent separately from the sub-goal. Treat the intent as fixed. "
            "Omit mental checks such as 'check alignment' or 'inspect the result'. Still judge any "
            "requested physical action or condition, including actually aligning the jaws. "
            "List every required action, end condition, spatial relation and constraint, including negatives, "
            "in order. Do not drop or weaken any requirement. A purpose is not an extra requirement. "
            "Check each against the views and robot report. Use the report for intermediate motion and "
            "both final views for the resulting pose, contact and object state. A command completing "
            "does not establish its physical effect. Moving closer is not alignment. A narrower gap is "
            "not centering. When intent and sub-goal require the same condition, judge it consistently. "
            "A fully achieved intermediate intent can pass even if the broader sub-goal is incomplete. "
            "If any requirement is contradicted, mark the sequence false, even if other parts succeeded. "
            "If none failed but any is unverified, use null. Only mark true if every requirement is "
            "supported. Never award partial credit.\n")
        intent_fields = ('  "intent_checks": a nonempty array of objects, one per requirement, each with '
                         '"requirement" (short phrase), "kind" ("positioning" only for approach alignment '
                         'that can be refined before contact, "physical" for everything else including '
                         'contact, clearance, object position, grip, release and constraints), '
                         '"met" (true, false or null), and "evidence" '
                         '(brief, specific observation),\n'
                         '  "sequence_success": true, false or null for the entire declared intent,\n'
                         '  "sequence_evidence": one sentence explaining the sequence verdict,\n'
                         '  "object_progress": null unless this sequence visibly advanced the target '
                         'object toward the sub-goal and that change persists in the AFTER views. '
                         'Otherwise give {"kind": "grasped", "evidence": "specific before/after observation"}. '
                         'Use "grasped" for a new secure grasp, "lifted" for a visible lift while held, '
                         'or "moved_toward_target" for controlled transport toward or into the requested '
                         'destination. Hovering, empty-arm motion, incidental nudges, an unchanged grip, '
                         'lost progress and uncertain evidence all require null.\n'
                         '  "approach_review": classify the actual motion independently of the '
                         'intent verdict. Give an object with "kind" ("approach" for positioning '
                         'or descending toward the target, "retreat" for backing away to retry, '
                         '"other" for grasp, lift, carry, release or other motions), '
                         '"harmful_contact" (impact, snagging or damage), "unintended_displacement" '
                         '(disturbed object, slip or shifted surroundings), each true, false or null '
                         'when unclear, and "evidence" (specific observations from both views). '
                         'A missed alignment alone does not establish contact or displacement. '
                         'For an approach with unintended displacement, keep that flag true and add '
                         '"minor_target_shift" and "still_graspable" inside approach_review. '
                         'Use true, false or null if unclear for each. Mark minor_target_shift true only '
                         'for a slight incidental shift of the target alone, without toppling, slipping, '
                         'dragging or disturbing anything else. Mark still_graspable true only if the '
                         'target remains positioned for immediate closure without realignment. '
                         'Describe the shift and final finger placement in evidence. For a gripper '
                         'closure with displacement add "closure_settling" inside approach_review. '
                         'Use true only when the sole motion is the target settling slightly between '
                         'the closing jaws, false for pushing, tipping, slipping or disturbing another '
                         'object, null if unclear. Describe the observed contact in evidence.\n')
        if "stopped_short" in robot_result:
            intent_fields += (
                '  "stop_review": separately assess the stopped pose from both views. Give an object '
                'with "object_secure" (same object still firmly held), "harmful_contact" (visible '
                'impact, snagging or damage), "unintended_displacement" (slip or disturbed scene), '
                'each true, false or null if unclear. Include "requirement" (copy the exact failed '
                'check if only the intended release pose was missed, otherwise null), and "evidence" '
                '(specific observations). A position error alone does not establish contact.\n')
    task_fields = ""
    if task and not intent:
        task_fields = (
            f'  "task_done": independently judge the overall task in the {label} views. '
            'Return true only if all requested end conditions are clearly satisfied, false if incomplete, '
            'null if uncertain. For placement, require the correct object resting at the destination '
            'and released from the jaws. A completed task can have a failed sub-goal, for example '
            'when the robot already placed the object instead of hovering over it. Keep "success" '
            'specific to the sub-goal,\n'
            '  "task_evidence": one sentence describing the visible overall outcome,\n')
    prompt = PROMPT.format(task_line=f"The overall task: {task}\n" if task else "", subgoal=subgoal,
                           task_fields=task_fields,
                           intent_question=intent_question, intent_fields=intent_fields,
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
        verdict = parse_verdict(response.output_text, require_intent=bool(intent))
        usage = getattr(response, "usage", None)
        verdict.usage = usage.model_dump() if hasattr(usage, "model_dump") else None
        return verdict
    except Exception as error:  # a failed judgement is "unknown", never a success
        return Verdict(None, error=f"{type(error).__name__}: {error}")
