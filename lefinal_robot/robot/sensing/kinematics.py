"""Forward kinematics on RUA's SO-101 URDF: RUA joint angles (rad) -> gripper_frame_link pose."""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

import numpy as np

from lefinal_robot.robot.units import JOINTS

URDF = Path(sys.prefix) / "share" / "hebbian-rua" / "robots" / "so101" / "robot.urdf"  # shipped with hebbian-rua
TOOL_LINK = "gripper_frame_link"


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


@cache
def _chain() -> list[tuple[str, np.ndarray, np.ndarray | None]]:
    """(joint name, fixed origin transform, axis or None) from the base to the tool link."""
    root = ET.parse(URDF).getroot()
    parent_joint = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, link = [], TOOL_LINK
    while link in parent_joint:
        joint = parent_joint[link]
        origin = joint.find("origin")
        xyz = [float(v) for v in (origin.get("xyz") or "0 0 0").split()]
        rpy = [float(v) for v in (origin.get("rpy") or "0 0 0").split()]
        fixed = np.eye(4)
        fixed[:3, :3], fixed[:3, 3] = _rpy(*rpy), xyz
        moving = joint.get("type") in ("revolute", "continuous") and joint.get("name") in JOINTS
        axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()]) if moving else None
        chain.append((joint.get("name"), fixed, axis))
        link = joint.find("parent").get("link")
    return chain[::-1]


def fk(joints_rad) -> np.ndarray:
    """4x4 pose of gripper_frame_link in the RUA world frame."""
    pose = np.eye(4)
    for name, fixed, axis in _chain():
        pose = pose @ fixed
        if axis is not None:
            turn = np.eye(4)
            turn[:3, :3] = _axis_rotation(axis, joints_rad[JOINTS.index(name)])
            pose = pose @ turn
    return pose
