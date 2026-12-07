"""PROPOSE: Astra picks the next sub-goal from the fixed vocabulary.

Given the task, both camera views and the history of sub-goals done/failed, Astra answers with one
vocabulary sentence (or says the task is done). The answer is validated against the vocabulary;
an invalid answer is retried once with the error. Each proposal carries its success-check spec:
the geometric check for its kind (judging.geometry) with the configured tolerances.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from autotune.loop.config import LoopConfig
from autotune.loop.vocabulary import SubGoal, parse

PROMPT = """You are planning a robot arm (SO-101, parallel gripper) one step at a time.
Task: {task}
Sub-goals so far (oldest first):
{history}
Choose the single next sub-goal, using EXACTLY one of these sentence forms:
  move the open gripper above the <object>
  grasp the <object>                    (close on it and lift it clear of the table)
  lift the <object>
  place the <object> on the <target>    (or: place the <object> in the <target>)
Use object names as you see them; known names: {known}.
{reach}{repeats}If the task is already complete in the images, set "done": true.
Answer in JSON: {{"done": false, "subgoal": "<sentence>", "reason": "<one sentence>", "success_check": "<what you would look for>"}}"""


@dataclass
class Proposal:
    done: bool
    subgoal: SubGoal | None
    reason: str
    vlm_check: str
    check: dict       # geometric success-check spec for this sub-goal kind
    raw: dict

    def to_dict(self) -> dict:
        d = asdict(self)
        d["subgoal"] = None if self.subgoal is None else {**asdict(self.subgoal), "text": self.subgoal.text}
        return d


def check_spec(goal: SubGoal, cfg: LoopConfig) -> dict:
    """The geometric check that will judge this sub-goal (see judging.geometry)."""
    if goal.kind == "above":
        return {"check": "above", "object": goal.obj, "xy_tolerance_m": cfg.above_xy_tolerance_m,
                "min_clearance_m": cfg.above_min_clearance_m}
    if goal.kind in ("grasp", "lift"):
        spec = {"check": goal.kind, "object": goal.obj, "contact_margin": cfg.contact_margin,
                "moved_tolerance_m": cfg.moved_tolerance_m}
        return spec | ({"lift_min_m": cfg.lift_min_m} if goal.kind == "lift" else {})
    if goal.kind == "place":
        target = cfg.object(goal.target)
        radius = target.footprint_radius_m if target else None
        return {"check": "place" if radius else "vlm_only", "object": goal.obj, "target": goal.target,
                "footprint_radius_m": radius}
    return {"check": goal.kind, "object": goal.obj}


def failing_streak(history: list[dict]) -> tuple[str | None, int]:
    """The sub-goal that failed most recently and how many times in a row it has failed (latest first)."""
    if not history or history[-1].get("success"):
        return None, 0
    text, count = history[-1].get("subgoal"), 0
    for h in reversed(history):
        if h.get("success") or h.get("subgoal") != text:
            break
        count += 1
    return text, count


def repeat_note(history: list[dict], cap: int) -> str:
    """A prompt line steering the proposer away from a sub-goal that keeps failing."""
    text, count = failing_streak(history)
    if not text:
        return ""
    if count >= cap:
        return (f"\"{text}\" has failed {count} times in a row (the limit). Do NOT propose it again: choose a "
                "different sub-goal or approach (another object, a different target, or an intermediate step).\n")
    return (f"\"{text}\" just failed. Only retry it if the images suggest it can work now; otherwise choose a "
            "different approach.\n")


def reach_note(history: list[dict]) -> str:
    """Reach warnings from the latest snapshot, so the plan accounts for hard-to-reach objects."""
    warnings = next((h["reach"] for h in reversed(history) if h.get("reach") is not None), [])
    if not warnings:
        return ""
    return ("Reach (from the latest snapshot; plan around it, e.g. approach from lower or tilted, or bring "
            "the object closer first):\n" + "\n".join(f"  - {w}" for w in warnings) + "\n")


def history_lines(history: list[dict]) -> str:
    if not history:
        return "  (none yet)"
    return "\n".join(f"  - {h['subgoal']}: {'succeeded' if h.get('success') else 'failed'}"
                     f"{' (by ' + h['by'] + ')' if h.get('by') else ''}" for h in history)


def propose(task: str, images: dict, history: list[dict], cfg: LoopConfig, ask=None) -> Proposal:
    if ask is None:
        from autotune.policies.vlm.ask import ask_json as ask
    known = ", ".join(spec.names[0] if spec.names else spec.key.replace("_", " ") for spec in cfg.objects)
    prompt = PROMPT.format(task=task, history=history_lines(history), known=known,
                           reach=reach_note(history), repeats=repeat_note(history, cfg.max_same_subgoal_failures))
    answer = {}
    for _ in range(2):
        answer = ask(prompt, images, effort=cfg.proposer_effort)
        if answer.get("done") is True:
            return Proposal(True, None, str(answer.get("reason", "")), "", {}, answer)
        goal = parse(str(answer.get("subgoal", "")))
        if goal is not None and goal.kind != "place_at":
            return Proposal(False, goal, str(answer.get("reason", "")), str(answer.get("success_check", "")),
                            check_spec(goal, cfg), answer)
        prompt += (f"\nYour previous answer {answer.get('subgoal')!r} is not one of the allowed sentence forms. "
                   "Answer again with one of them exactly.")
    raise ValueError(f"proposer did not return a vocabulary sub-goal: {answer}")
