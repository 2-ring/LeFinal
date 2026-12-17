"""Where the SO-101 can put its gripper pointing (nearly) straight down, from the URDF alone.

    max_down_height(0.32)   # highest tool height (m) reachable at 32 cm from the base with <= 15 deg tilt

Samples the joint space once (seeded, cached) through the URDF chain and keeps, per distance from
the base, the highest gripper_frame_link height whose gripper axis is within the tilt limit of
straight down. It is an estimate (URDF joint limits, 1 cm distance bins), used to warn the
planner when a straight-down hover over an object is out of reach; RUA's preview is the authority.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from functools import cache

import numpy as np

from autotune.robot.sensing.kinematics import URDF, _chain
from autotune.robot.units import JOINTS

BIN_M = 0.01


def _batch_fk(q: np.ndarray) -> np.ndarray:
    """fk() for many joint vectors at once: (N, 5) radians -> (N, 4, 4)."""
    pose = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    for name, fixed, axis in _chain():
        pose = pose @ fixed
        if axis is not None:
            a = axis / np.linalg.norm(axis)
            k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            angle = q[:, JOINTS.index(name)][:, None, None]
            turn = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
            turn[:, :3, :3] = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
            pose = pose @ turn
    return pose


@cache
def _table(tilt_deg: float, samples: int = 200_000) -> np.ndarray:
    """Highest straight-down tool height per 1 cm distance bin (NaN where none)."""
    root = ET.parse(URDF).getroot()
    limits = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
              for j in root.findall("joint") if j.find("limit") is not None}
    lo = np.array([limits[j][0] for j in JOINTS])
    hi = np.array([limits[j][1] for j in JOINTS])
    q = lo + (hi - lo) * np.random.default_rng(0).random((samples, len(JOINTS)))
    q[:, 0] = 0.0  # the base pan only rotates the reach map
    pose = _batch_fk(q)
    r = np.hypot(pose[:, 0, 3], pose[:, 1, 3])
    z = pose[:, 2, 3]
    down = -pose[:, 2, 2] >= math.cos(math.radians(tilt_deg))  # gripper axis within tilt of -Z
    bins = np.full(int(0.6 / BIN_M), -np.inf)
    index = (r[down] / BIN_M).astype(int)
    keep = index < len(bins)
    np.maximum.at(bins, index[keep], z[down][keep])
    bins[np.isinf(bins)] = np.nan
    return bins


def max_down_height(distance_m: float, tilt_deg: float = 15.0) -> float | None:
    """Highest tool height (m, table = 0) reachable pointing down at this distance from the base, or None."""
    bins = _table(float(tilt_deg))
    b = int(distance_m / BIN_M)
    if not 0 <= b < len(bins) or math.isnan(bins[b]):
        return None
    return float(bins[b])
