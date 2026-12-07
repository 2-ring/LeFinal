"""Stand-camera model in the RUA world frame: pixel -> 3D point on a horizontal plane.

The calibration file holds OpenCV intrinsics (K, distortion) and the world->camera
pose (rvec, tvec) fitted by lefinal_robot.robot.sensing.stand_calibration from gripper positions the arm
reports (RUA forward kinematics) and the matching marker pixels in stand images.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lefinal_robot.paths import STAND_CALIBRATION as DEFAULT_PATH


@dataclass
class CameraModel:
    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    width: int
    height: int
    rms_pixels: float = float("nan")
    holdout_error_m: float = float("nan")

    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(self.rvec)[0]

    @property
    def center_world(self) -> np.ndarray:
        return (-self.R.T @ self.tvec.reshape(3)).reshape(3)

    def project(self, points_world: np.ndarray) -> np.ndarray:
        """World points (N, 3) -> pixels (N, 2)."""
        pixels, _ = cv2.projectPoints(np.asarray(points_world, float).reshape(-1, 1, 3),
                                      self.rvec, self.tvec, self.K, self.dist)
        return pixels.reshape(-1, 2)

    def ray(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """Camera centre and unit direction (world frame) through pixel (u, v)."""
        normalized = cv2.undistortPoints(np.array([[[u, v]]], float), self.K, self.dist).reshape(2)
        direction_camera = np.array([normalized[0], normalized[1], 1.0])
        direction_world = self.R.T @ direction_camera
        return self.center_world, direction_world / np.linalg.norm(direction_world)

    def pixel_to_plane(self, u: float, v: float, z: float) -> np.ndarray:
        """Intersect the ray through (u, v) with the horizontal plane at height z (metres)."""
        origin, direction = self.ray(u, v)
        if abs(direction[2]) < 1e-6:
            raise ValueError("The ray is parallel to that plane")
        s = (z - origin[2]) / direction[2]
        if s <= 0:
            raise ValueError("That plane is behind the camera along this pixel's ray")
        return origin + s * direction

    def to_json(self) -> dict:
        return {
            "K": self.K.tolist(), "dist": self.dist.reshape(-1).tolist(),
            "rvec": self.rvec.reshape(-1).tolist(), "tvec": self.tvec.reshape(-1).tolist(),
            "width": self.width, "height": self.height,
            "rms_pixels": self.rms_pixels, "holdout_error_m": self.holdout_error_m,
        }

    @classmethod
    def from_json(cls, data: dict) -> "CameraModel":
        return cls(np.array(data["K"], float), np.array(data["dist"], float),
                   np.array(data["rvec"], float), np.array(data["tvec"], float),
                   int(data["width"]), int(data["height"]),
                   float(data.get("rms_pixels", "nan")), float(data.get("holdout_error_m", "nan")))

    def save(self, path: Path = DEFAULT_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "CameraModel":
        return cls.from_json(json.loads(Path(path).read_text()))


def fit(world: np.ndarray, pixels: np.ndarray, width: int, height: int) -> CameraModel:
    """Fit intrinsics, distortion and pose from non-coplanar world/pixel pairs."""
    world = np.asarray(world, np.float32).reshape(-1, 3)
    pixels = np.asarray(pixels, np.float32).reshape(-1, 2)
    focal = 0.6 * width   # wide-angle starting guess; refined below
    K0 = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], float)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [world], [pixels], (width, height), K0, np.zeros(5), flags=flags)
    return CameraModel(K, dist.reshape(-1), rvecs[0].reshape(3), tvecs[0].reshape(3), width, height, float(rms))
