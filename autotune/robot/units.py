"""Joint units: RUA radians/gripper opening  <->  LeRobot midpoint degrees/gripper percent.

The arm keeps the existing policy convention. RUA gripper opening in 0..1 interpolates
between the profile's closed and open angles. Feedback may be outside that interval.
LeRobot (MolmoAct2 training data): degrees = (steps - mid)
* 360/4095 with mid the calibrated range midpoint; gripper percent = (steps - min)/(max - min).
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
GRIPPER_CENTER = 2047  # RUA 0.1.11 motor 6 readback at the configured offset angle


@dataclass(frozen=True)
class GripperTravel:
    """RUA opening endpoints in radians and the encoder reference used by the harness."""
    closed: float = 0.0
    opened: float = 1.5
    encoder_center: int = GRIPPER_CENTER

    @classmethod
    def from_profile(cls, profile: dict, encoder_center: int = GRIPPER_CENTER) -> "GripperTravel":
        cfg = profile.get("gripper", {})
        closed = cfg.get("closed_position_radians", cls.closed)
        opened = cfg.get("open_position_radians", cls.opened)
        if not math.isfinite(closed) or not math.isfinite(opened) or closed >= opened:
            raise ValueError("Invalid RUA gripper travel")
        return cls(closed, opened, encoder_center)

    @classmethod
    def for_run(cls, run: Path) -> "GripperTravel":
        # Reproduce the original policy units. Earlier logs used center 2048 and zero-radian close.
        path = run / "meta.json"
        meta = json.loads(path.read_text()) if path.exists() else {}
        profile = tomllib.loads(meta.get("rua_profile") or "")
        return cls.from_profile(profile, meta.get("gripper_encoder_center", 2048))

    def angle(self, opening):
        return self.closed + (self.opened - self.closed) * np.asarray(opening)

    def opening(self, angle):
        return (angle - self.closed) / (self.opened - self.closed)


@dataclass(frozen=True)
class Units:
    offsets: tuple[float, ...]
    gripper_offset: float
    mids: tuple[float, ...]
    gripper_range: tuple[float, float]
    joint_ranges: tuple[tuple[float, float], ...] = ()
    travel: GripperTravel = GripperTravel()

    @classmethod
    def load(cls, profile: Path = PROFILE, calibration_dir: Path = FOLLOWER_CALIBRATION_DIR,
             *, run: Path | None = None) -> "Units":
        config = tomllib.loads(Path(profile).read_text())
        feetech = config["feetech"]
        travel = GripperTravel.from_profile(config) if run is None else GripperTravel.for_run(run)
        cal = json.loads((Path(calibration_dir) / f"{feetech['calibration_ids']['arm']}.json").read_text())
        # The conversion below assumes RUA's joint signs are all +1 and LeRobot's drive_mode is 0.
        if any(sign != 1 for sign in feetech.get("joint_signs", [1] * 5)):
            raise ValueError(f"units: joint_signs {feetech['joint_signs']} unsupported (expected all 1)")
        if any(cal[j].get("drive_mode", 0) != 0 for j in (*JOINTS, "gripper")):
            raise ValueError("units: a calibrated motor has drive_mode != 0, which this conversion does not handle")
        ranges = tuple((cal[j]["range_min"], cal[j]["range_max"]) for j in (*JOINTS, "gripper"))
        if any(not 0 <= lo < hi <= 4095 for lo, hi in ranges):
            raise ValueError("Invalid SO-101 motor calibration range")
        return cls(tuple(feetech.get("joint_offsets_radians", [0.0] * 5)), feetech.get("gripper_offset_radians", 0.0),
                   tuple((lo + hi) / 2 for lo, hi in ranges[:-1]), ranges[-1], ranges[:-1], travel)

    def action_limits(self) -> np.ndarray:
        """Inclusive lower/upper limits in policy units, before conversion or clipping."""
        if len(self.joint_ranges) != len(JOINTS):
            raise ValueError("Missing calibrated arm joint limits")
        ticks = np.asarray(self.joint_ranges, float).T
        degrees = (ticks - self.mids) * 360 / 4095
        # The RUA jaw's 0..1 travel can cover only part of the calibrated travel.
        jaw = self.gripper_to_percent(np.array([0., 1.]))
        limits = np.column_stack((degrees, jaw))
        if not np.isfinite(limits).all() or np.any(limits[0] >= limits[1]):
            raise ValueError("Invalid or empty commandable range")
        return limits

    # RUA -> LeRobot
    def joints_to_degrees(self, rad: np.ndarray) -> np.ndarray:
        rad = np.atleast_2d(rad)
        steps = (rad - np.array(self.offsets)) / STEP + 2048
        return (steps - np.array(self.mids)) * 360 / 4095

    def gripper_steps(self, opening):
        """Encoder reading before clipping to the calibration range."""
        return (self.travel.angle(opening) - self.gripper_offset) / STEP + self.travel.encoder_center

    def gripper_to_percent(self, opening: np.ndarray) -> np.ndarray:
        steps = self.gripper_steps(opening)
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
        angle = (steps - self.travel.encoder_center) * STEP + self.gripper_offset
        return np.clip(self.travel.opening(angle), 0.0, 1.0)

    def from_lerobot(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N,6) LeRobot degrees + gripper percent -> ((N,5) rad, (N,) opening)."""
        values = np.atleast_2d(values)
        return self.degrees_to_joints(values[:, :5]), self.percent_to_gripper(values[:, 5])
