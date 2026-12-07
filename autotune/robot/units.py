"""Joint units: RUA radians/gripper opening  <->  LeRobot midpoint degrees/gripper percent.

RUA: angle = (steps - 2048) * 2pi/4096 + offset (offsets from robot/station/so101.toml); the gripper
opening g in 0..1 is angle 1.5*g. LeRobot (MolmoAct2 training data): degrees = (steps - mid)
* 360/4095 with mid the calibrated range midpoint; gripper percent = (steps - min)/(max - min).
Both read the same motor steps, so converting through steps is exact.
"""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autotune.paths import FOLLOWER_CALIBRATION_DIR, PROFILE

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
LEROBOT_NAMES = [f"{j}.pos" for j in JOINTS] + ["gripper.pos"]
STEP = 2 * math.pi / 4096
GRIPPER_OPEN_RAD = 1.5  # RUA so101 profile: opening 1.0 <-> 1.5 rad


@dataclass(frozen=True)
class Units:
    offsets: tuple[float, ...]
    gripper_offset: float
    mids: tuple[float, ...]
    gripper_range: tuple[float, float]

    @classmethod
    def load(cls, profile: Path = PROFILE, calibration_dir: Path = FOLLOWER_CALIBRATION_DIR) -> "Units":
        feetech = tomllib.loads(Path(profile).read_text())["feetech"]
        cal = json.loads((Path(calibration_dir) / f"{feetech['calibration_ids']['arm']}.json").read_text())
        # The conversion below assumes RUA's joint signs are all +1 and LeRobot's drive_mode is 0.
        if any(sign != 1 for sign in feetech.get("joint_signs", [1] * 5)):
            raise ValueError(f"units: joint_signs {feetech['joint_signs']} unsupported (expected all 1)")
        if any(cal[j].get("drive_mode", 0) != 0 for j in (*JOINTS, "gripper")):
            raise ValueError("units: a calibrated motor has drive_mode != 0, which this conversion does not handle")
        return cls(tuple(feetech.get("joint_offsets_radians", [0.0] * 5)), feetech.get("gripper_offset_radians", 0.0),
                   tuple((cal[j]["range_min"] + cal[j]["range_max"]) / 2 for j in JOINTS),
                   (cal["gripper"]["range_min"], cal["gripper"]["range_max"]))

    # RUA -> LeRobot
    def joints_to_degrees(self, rad: np.ndarray) -> np.ndarray:
        rad = np.atleast_2d(rad)
        steps = (rad - np.array(self.offsets)) / STEP + 2048
        return (steps - np.array(self.mids)) * 360 / 4095

    def gripper_to_percent(self, opening: np.ndarray) -> np.ndarray:
        steps = (GRIPPER_OPEN_RAD * np.asarray(opening) - self.gripper_offset) / STEP + 2048
        lo, hi = self.gripper_range
        return np.clip((steps - lo) / (hi - lo) * 100, 0, 100)

    def to_lerobot(self, joints_rad: np.ndarray, gripper_opening: np.ndarray) -> np.ndarray:
        """(N,5) rad + (N,) opening -> (N,6) LeRobot degrees + gripper percent."""
        return np.c_[self.joints_to_degrees(joints_rad), self.gripper_to_percent(gripper_opening)]

    # LeRobot -> RUA
    def degrees_to_joints(self, deg: np.ndarray) -> np.ndarray:
        deg = np.atleast_2d(deg)
        steps = deg * 4095 / 360 + np.array(self.mids)
        return (steps - 2048) * STEP + np.array(self.offsets)

    def percent_to_gripper(self, percent: np.ndarray) -> np.ndarray:
        lo, hi = self.gripper_range
        steps = lo + np.asarray(percent) / 100 * (hi - lo)
        return np.clip(((steps - 2048) * STEP + self.gripper_offset) / GRIPPER_OPEN_RAD, 0.0, 1.0)

    def from_lerobot(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N,6) LeRobot degrees + gripper percent -> ((N,5) rad, (N,) opening)."""
        values = np.atleast_2d(values)
        return self.degrees_to_joints(values[:, :5]), self.percent_to_gripper(values[:, 5])
