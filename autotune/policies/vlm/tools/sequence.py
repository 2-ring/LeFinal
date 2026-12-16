"""Checks before dispatch to RUA. Never rewrite a pose or run a prefix of a rejected request."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from numbers import Real

from hebbian_rua import RobotToolResult

# A 35 mm cube has little room for a centimetre-scale projection error.
MAX_PREVIEW_MM = 10
MAX_PREVIEW_DEG = 5
PROBE = ("After closing, send one short test lift (10-60 mm up, at most 20 mm sideways, "
         "max_joint_speed_degrees_per_second <= 30, no waypoints or gripper change), "
         "or reopen in place to retry. Inspect both cameras before carrying.")


@dataclass(frozen=True)
class GraspCheck:
    position_mm: tuple[float, float, float]
    contact: bool

    def lifted(self, z_m: float) -> bool:
        return z_m * 1000 - self.position_mm[2] >= 10

    def message(self, opening: float, z_m: float) -> str:
        if self.lifted(z_m):
            dz = z_m * 1000 - self.position_mm[2]
            return (f"Tool rose {dz:.0f} mm. Opening {opening:.3f}. Verify the object rose with the jaws "
                    "and remains held. Give held_evidence from both current cameras before moving "
                    "farther. An unchanged opening can hide a drop. If lost, reopen in place.")
        if self.contact:
            return f"Possible contact, opening {opening:.3f}. A blockage can look the same. {PROBE}"
        return (f"Reached full close, opening {opening:.3f}. Likely empty. Reopen and realign unless "
                f"you see retained material. {PROBE}")


@dataclass(frozen=True)
class Withdrawal:
    """Remember a measured approach above the release point until the open tool is clear."""

    release_mm: tuple[float, float, float]
    clearance_mm: float
    opening_before_release: float
    approach: dict | None = None

    def message(self) -> str:
        note = ("After release, withdraw the open gripper straight up to clear the rim before "
                f"travelling or finishing. Reach at least {self.clearance_mm:.0f} mm measured Z. "
                "Use one goal within 20 mm of release XY, speed <= 30 deg/s, no waypoints or gripper change. "
                "Check the new view. If obstructed, stop and report the issue.")
        if self.approach:
            note += f" Previously reached above this position: {json.dumps(self.approach)}."
        return note

    def check(self, steps: list, poses: list, z_mm: float) -> None:
        if (len(steps) != 1 or len(poses) != 1 or steps[0].get("waypoints")
                or "gripper_opening" in steps[0] or not _slow(steps[0], poses[0])):
            raise ValueError(self.message())
        x, y, z = poses[0]["position_mm"]
        if z <= z_mm or math.dist(self.release_mm[:2], (x, y)) > 20:
            raise ValueError(self.message())


def _slow(step, pose):
    # RUA allows a cap on either level. Do not rely on precedence.
    speeds = [part["max_joint_speed_degrees_per_second"] for part in (step, pose)
              if part.get("max_joint_speed_degrees_per_second") is not None]
    return bool(speeds) and all(type(s) in (int, float) and 0 < s <= 30 for s in speeds)


def after_gripper(result: RobotToolResult, previous: float | None) -> GraspCheck | None:
    """Only inspect successful, isolated closes. A thin rim can stop just short of zero."""
    steps = result.call.arguments["steps"]
    if result.is_error or len(steps) != 1 or "gripper_opening" not in steps[0]:
        return None
    requested = steps[0]["gripper_opening"]
    if previous is None or requested >= previous:
        return None
    record = result.data["steps"][0][0]["record"]
    phase = record["phase"]
    kind = phase["completion"]["gripper"]["kind"]
    if kind == "stopped_short" or requested == 0:
        return GraspCheck(tuple(p * 1000 for p in phase["achieved"]["position"]), kind == "stopped_short")
    return None


def check_steps(steps: list, opening: float | None, grasp: GraspCheck | None) -> list[dict]:
    """Validate stage boundaries, returning Cartesian targets in path order for preview."""
    poses = []
    initial = opening
    for step in steps:
        if not isinstance(step, dict) or not isinstance(step.get("waypoints", []), list):
            raise ValueError("Use objects for steps and an array of waypoints")
        waypoints = step.get("waypoints", [])
        for part in [step, *waypoints]:
            if not isinstance(part, dict):
                raise ValueError("Invalid waypoint")
            target = part.get("gripper_opening")
            if target is None:
                continue
            if not isinstance(target, Real) or isinstance(target, bool) or not 0 <= target <= 1:
                raise ValueError("Gripper opening must be between 0 and 1")
            if (opening is None or target < opening or target == 0) and (
                    len(steps) != 1 or "goal" in step or waypoints):
                raise ValueError("Send a close alone in one gripper-only step. First descend and inspect "
                                 "the jaws. After closing inspect the new observation before lifting.")
            opening = target
        poses.extend(w.get("at") for w in waypoints)
        if "goal" in step:
            poses.append(step["goal"])
    for pose in poses:
        xyz = pose.get("position_mm") if isinstance(pose, dict) else None
        if not isinstance(xyz, list) or len(xyz) != 3 or not all(
                type(v) in (int, float) and math.isfinite(v) for v in xyz):
            raise ValueError("Use finite Cartesian position_mm coordinates")
    if grasp:
        if len(steps) != 1 or steps[0].get("waypoints"):
            raise ValueError(PROBE)
        if not poses and (initial is None or opening <= initial):
            raise ValueError(PROBE)
        if poses:
            step = steps[0]
            x, y, z = poses[0]["position_mm"]
            x0, y0, z0 = grasp.position_mm
            if ("gripper_opening" in step or not _slow(step, poses[0])
                    or not 10 <= z - z0 <= 60 or math.hypot(x - x0, y - y0) > 20):
                raise ValueError(PROBE)
    return poses


def check_retention(args: dict, opening: float) -> None:
    """Require a visual assessment from both views. The final verdict remains independent."""
    steps = args["steps"]
    if (len(steps) == 1 and "goal" not in steps[0] and not steps[0].get("waypoints")
            and (steps[0].get("gripper_opening") or 0) > opening):
        return
    evidence = args.get("held_evidence")
    if not isinstance(evidence, dict) or not all(
            isinstance(evidence.get(k), str) and evidence[k].strip() for k in ("stand", "wrist")):
        raise ValueError("Describe what shows the object is still held in held_evidence.stand and "
                         "held_evidence.wrist, or reopen in place if empty. If unsure, observe or finish.")


def check_preview(data: object, count: int) -> None:
    """Inspect the SDK's unrounded SI results. A projection can succeed far from the goal."""
    try:
        if len(data["results"]) != count:
            raise ValueError("Incomplete pose preview")
        for i, row in enumerate(data["results"], 1):
            answer = row["answer"]
            if answer["status"] != "projected":
                raise ValueError(f"Pose {i} was refused during preview")
            outcome = answer["projection"]["outcome"]
            if outcome["kind"] != "projected":
                raise ValueError(f"Pose {i} was not projected")
            pose = outcome["pose"]
            mm = pose["position_error_meters"] * 1000
            deg = math.degrees(pose["orientation_error_radians"])
            if not (0 <= mm <= MAX_PREVIEW_MM and 0 <= deg <= MAX_PREVIEW_DEG):
                raise ValueError(f"Pose {i} projects {mm:.1f} mm and {deg:.1f} degrees off target. "
                                 "Use preview_pose to revise the height or approach before retrying.")
    except (KeyError, TypeError) as error:
        raise ValueError("Cannot validate RUA pose preview") from error
