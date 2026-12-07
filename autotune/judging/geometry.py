"""Geometric checks for sub-goals whose success is a measurable fact.

Positions are robot-frame metres. Objects are located by pointing in the calibrated stand camera
(top centre at the object's known height), the gripper position is RUA's tool pose
(gripper_frame_link, near the jaw tips), gripper openings are RUA's 0 (closed) .. 1 (open).

    above X     gripper within above_xy_tolerance_m of X in the table plane, and at least
                above_min_clearance_m above X's top
    grasp X     jaws stopped on something (measured opening exceeds the commanded one by
                contact_margin) AND X is no longer at its starting table position
    lift X      as grasp, and the gripper is at least lift_min_m above X's starting top
    place X on/in Y   X located within Y's footprint (known radius around Y's centre), jaws not on it
    place X at (x, y) X located within moved_tolerance_m of (x, y)  (reset tasks)

A check returns success=None when it cannot decide (an input is missing); combine() then falls
back to the VLM. Where a check decides, geometry wins.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from autotune.judging.verifier import Verdict
from autotune.loop.config import LoopConfig
from autotune.loop.vocabulary import SubGoal


@dataclass
class GeoResult:
    success: bool | None
    evidence: str
    measurements: dict = field(default_factory=dict)


def _xy_distance(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def gripper_contact(commanded: float | None, measured: float | None, margin: float) -> bool | None:
    """Jaws stopped on something: told to close further than they did."""
    if commanded is None or measured is None:
        return None
    return measured - commanded >= margin


def above(tool, obj, cfg: LoopConfig) -> GeoResult:
    if tool is None or obj is None:
        return GeoResult(None, "missing gripper or object position")
    d, clearance = _xy_distance(tool, obj), float(tool[2] - obj[2])
    ok = d <= cfg.above_xy_tolerance_m and clearance >= cfg.above_min_clearance_m
    return GeoResult(ok, f"gripper {100 * d:.1f} cm from the object in plan (limit {100 * cfg.above_xy_tolerance_m:.0f}), "
                         f"{100 * clearance:.1f} cm above its top (need {100 * cfg.above_min_clearance_m:.0f})",
                     {"xy_distance_m": d, "clearance_m": clearance})


def displaced(before, after, cfg: LoopConfig) -> bool | None:
    """Is the object no longer at its starting table position? (not found counts as moved)"""
    if before is None:
        return None
    if after is None:
        return True
    return _xy_distance(before, after) > cfg.moved_tolerance_m or after[2] - before[2] > cfg.moved_tolerance_m


def grasp(contact: bool | None, before, after, cfg: LoopConfig) -> GeoResult:
    moved = displaced(before, after, cfg)
    if contact is None or moved is None:
        return GeoResult(None, "missing gripper readings or starting position")
    return GeoResult(contact and moved, f"jaws {'stopped on an object' if contact else 'closed on nothing'}; "
                                        f"object {'left' if moved else 'still at'} its table position",
                     {"contact": contact, "moved_from_table": moved})


def lift(contact: bool | None, before, after, tool, cfg: LoopConfig) -> GeoResult:
    held = grasp(contact, before, after, cfg)
    if held.success is None or tool is None:
        return GeoResult(None, held.evidence if held.success is None else "missing gripper position")
    height = float(tool[2] - before[2])
    ok = bool(held.success and height >= cfg.lift_min_m)
    return GeoResult(ok, f"{held.evidence}; gripper {100 * height:.1f} cm above the object's start (need {100 * cfg.lift_min_m:.0f})",
                     {**held.measurements, "height_m": height})


def place(after, target, radius: float | None, contact: bool | None) -> GeoResult:
    if after is None or target is None or radius is None:
        return GeoResult(None, "missing object or target position, or unknown target footprint")
    d = _xy_distance(after, target)
    released = contact is not True
    ok = d <= radius and released
    return GeoResult(ok, f"object {100 * d:.1f} cm from the target centre (footprint {100 * radius:.0f} cm); "
                         f"{'released' if released else 'still held'}", {"xy_distance_m": d, "released": released})


def place_at(after, xy, cfg: LoopConfig) -> GeoResult:
    if after is None:
        return GeoResult(None, "object not found")
    d = _xy_distance(after, xy)
    return GeoResult(d <= cfg.moved_tolerance_m, f"object {100 * d:.1f} cm from ({xy[0]:.2f}, {xy[1]:.2f})",
                     {"xy_distance_m": d})


def check(goal: SubGoal, before: dict, after: dict, tool, commanded: float | None, measured: float | None,
          cfg: LoopConfig) -> GeoResult:
    """The geometric verdict for a vocabulary sub-goal; `before`/`after` map object names to xyz (or None)."""
    contact = gripper_contact(commanded, measured, cfg.contact_margin)
    obj_before, obj_after = before.get(goal.obj), after.get(goal.obj)
    if goal.kind == "above":
        return above(tool, obj_after if obj_after is not None else obj_before, cfg)
    if goal.kind == "grasp":
        return grasp(contact, obj_before, obj_after, cfg)
    if goal.kind == "lift":
        return lift(contact, obj_before, obj_after, tool, cfg)
    if goal.kind == "place":
        target = after.get(goal.target) if after.get(goal.target) is not None else before.get(goal.target)
        spec = cfg.object(goal.target)
        return place(obj_after, target, spec.footprint_radius_m if spec else None, contact)
    if goal.kind == "place_at":
        return place_at(obj_after, goal.at_xy, cfg)
    return GeoResult(None, f"no geometric check for {goal.kind}")


def combine(geo: GeoResult | None, vlm: Verdict) -> Verdict:
    """Geometry decides where it can; otherwise the VLM verdict stands."""
    if geo is None or geo.success is None:
        return Verdict(vlm.success, vlm.evidence, vlm.scene_effect, vlm.error, "vlm",
                       None if geo is None else asdict(geo), None)
    return Verdict(geo.success, geo.evidence, vlm.scene_effect, None, "geometry", asdict(geo), vlm.to_dict())
