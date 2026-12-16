"""Locate a pixel in the exact stand image that Astra saw, optionally relative to the fixed jaw."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from hebbian_rua import RobotToolCall, RobotToolResult, RobotToolSpec
from scipy.spatial.transform import Rotation

from autotune.robot.sensing.camera_model import CameraModel
from autotune.robot.sensing.stand_calibration import red_blobs

NAME = "locate"
# Fixed-jaw tape centre in the tool frame, from the 2026-12-14 stand fit.
# This is a physical offset on this gripper, not a fixed camera or world-space shift.
MARKER_M = np.array([.0094, .0017, -.0269])

SPEC = RobotToolSpec(
    name=NAME,
    description=(
        "Point in the latest stand image to get a rough robot-frame position in mm. Give the height "
        "of the point in metres (object height for top centre, 0 for table). When visible also give "
        "fixed_jaw_px, the centre of the red strip on the fixed finger in this SAME image, to check "
        "camera alignment. Check both marks in the returned image before using the estimate."),
    parameters_schema={
        "type": "object", "additionalProperties": False, "required": ["x_px", "y_px", "height_m"],
        "properties": {
            "x_px": {"type": "number", "minimum": 0, "description": "Pixel column from the left"},
            "y_px": {"type": "number", "minimum": 0, "description": "Pixel row from the top"},
            "height_m": {"type": "number", "minimum": 0, "description": "Height above table in metres"},
            "fixed_jaw_px": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                             "description": "[x, y] of red finger strip. Omit if hidden. Never the red tape roll."},
            "label": {"type": "string", "description": "What you are pointing at"},
        }},
)


@dataclass(frozen=True)
class StandView:
    jpeg: bytes
    arm: dict  # RUA's unrounded SI observation, paired with this image
    captured_ns: int | None


def _pixel(coords, width, height):
    x, y = coords
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"Pixel outside the {width}x{height} stand image")
    return float(x), float(y)


def _check_ray(model, uv):
    # Wide-angle undistortion can return a finite but completely wrong ray at the edge.
    origin, ray = model.ray(*uv)
    if not np.linalg.norm(model.project([origin + ray])[0] - uv) <= 1:
        raise ValueError("Pixel outside reliable lens coverage. Choose a point nearer the image centre")


def _basis(ray):
    """World-up reference keeps roll fixed when matching one bearing."""
    right = np.cross(ray, [0, 0, 1])
    if np.linalg.norm(right) < 1e-6:
        raise ValueError("Cannot infer pan from a vertical ray")
    right /= np.linalg.norm(right)
    return np.array([right, np.cross(right, ray), ray])


def jaw_relative_point(model, target_px, height_m, marker_px, marker_xyz):
    """Estimate pan and tilt for this lookup only, assuming a fixed optical centre.

    One mark cannot recover translation, roll or depth. Never change the calibration.
    """
    origin, observed = model.ray(*marker_px)
    expected = marker_xyz - origin
    expected /= np.linalg.norm(expected)
    if not observed @ expected > np.cos(np.deg2rad(12)):
        raise ValueError("Fixed-jaw bearing disagrees by over 12 degrees. Check the strip and calibration")
    _, target = model.ray(*target_px)
    direction = _basis(expected).T @ _basis(observed) @ target
    if direction[2] >= -1e-6 or height_m >= origin[2]:
        raise ValueError("Target ray does not meet the requested plane in front of the camera")
    return origin + direction * ((height_m - origin[2]) / direction[2])


def _marker(view, image, hint):
    arm = view.arm
    if arm.get("mode") != "holding" or arm.get("active_command"):
        raise ValueError("Wait for the arm to hold before using the fixed jaw")
    if view.captured_ns is None or abs(view.captured_ns - int(arm["sampled_unix_nano"])) > 120_000_000:
        raise ValueError("Stand and arm samples are not time matched. Observe again")
    tool = arm["tool"]
    xyz = np.asarray(tool["position"]) + Rotation.from_quat(tool["quaternion"]).apply(MARKER_M)
    # A red task object can also be present. Do not choose a blob by its size or predicted location.
    matches = [(u, v) for u, v, area in red_blobs(image)
               if 65 <= area <= 1800 and np.hypot(u - hint[0], v - hint[1]) <= 18]
    if len(matches) != 1:
        raise ValueError("No unique red strip at fixed_jaw_px. Recheck the pixel or omit it if hidden")
    return matches[0], xyz


def locate(model: CameraModel, view: StandView | None, call: RobotToolCall) -> RobotToolResult:
    try:
        if view is None:
            raise ValueError("No corresponding stand image. Observe the scene again")
        args = call.arguments
        image = cv2.imdecode(np.frombuffer(view.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[1::-1] != (model.width, model.height):
            raise ValueError("Stand image does not match calibration resolution")
        uv = _pixel((args["x_px"], args["y_px"]), model.width, model.height)
        _check_ray(model, uv)
        height = float(args["height_m"])
        if not 0 <= height < model.center_world[2]:
            raise ValueError("height_m must be in metres between the table and camera")
        raw = point = model.pixel_to_plane(*uv, height)
        data = {"pixel": list(uv), "height_m": height, "raw_xyz_m": raw.tolist()}
        note = "No jaw reference. Camera drift is unchecked. Use only for a coarse hover."
        if "fixed_jaw_px" in args:
            hint = _pixel(args["fixed_jaw_px"], model.width, model.height)
            marker, xyz = _marker(view, image, hint)
            _check_ray(model, marker)
            if np.linalg.norm(np.subtract(marker, uv)) < 30:
                raise ValueError("Target and red strip overlap. Recheck the strip or omit fixed_jaw_px")
            point = jaw_relative_point(model, uv, height, marker, xyz)
            shift = float(np.linalg.norm(point - raw))
            data.update(fixed_jaw_px=list(marker), marker_xyz_m=xyz.tolist(), shift_m=shift)
            cv2.circle(image, tuple(map(round, marker)), 17, (255, 255, 0), 3)
            note = (f"Jaw reference shifts this estimate by {shift*1000:.0f} mm. Check cyan ring on fixed "
                    "finger strip. Pan/tilt estimate only, recheck from a hover before descending.")
        if not np.isfinite(point).all():
            raise ValueError("Invalid stand projection")
        cv2.drawMarker(image, tuple(map(round, uv)), (0, 0, 255), cv2.MARKER_CROSS, 40, 2)
        cv2.circle(image, tuple(map(round, uv)), 14, (0, 0, 255), 2)
        marked = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        data.update(x=float(point[0]), y=float(point[1]), z=float(point[2]))
        text = (f"{args.get('label', 'point')} (red cross) estimated world position_mm="
                f"{np.round(point*1000, 1).tolist()}. {note}")
        return RobotToolResult(call, text, is_error=False, data=data, cameras={"stand_marked": marked})
    except (KeyError, ValueError, TypeError, cv2.error) as error:
        return RobotToolResult(call, f"locate failed: {error}", is_error=True, data=str(error))
