"""A wrist-camera reference for the rigid SO-101, independent of the target object."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class WristGuide:
    text: str
    jpeg: bytes


def changed_fraction(before: bytes, after: bytes) -> float:
    """Fraction of the stationary wrist view that changed since Astra saw it.

    Average over tiles to suppress JPEG noise, and subtract the per-channel
    median shift to tolerate auto-exposure. This measures change, not a grasp.
    """
    def thumbnail(jpeg):
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_4) if jpeg else None
        if image is None:
            raise ValueError("Invalid wrist image")
        return image.shape, cv2.resize(image, (40, 30), interpolation=cv2.INTER_AREA).astype(np.float32)

    shape, a = thumbnail(before)
    new_shape, b = thumbnail(after)
    if shape != new_shape:
        raise ValueError("Wrist image size changed")
    delta = b - a
    delta -= np.median(delta, axis=(0, 1))
    return float(np.mean(np.max(np.abs(delta), axis=2) > 35))


def _fixed_tip(image: np.ndarray) -> tuple[int, int] | None:
    """Identify the taped finger on this mount. Abstain if occluded or off its usual axis."""
    if image.shape[:2] != (480, 640):
        return None
    h, s, v = cv2.split(cv2.cvtColor(image[350:, 165:325], cv2.COLOR_BGR2HSV))
    red = ((h < 9) | (h >= 170)) & (s >= 120) & (v >= 70)
    mask = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, height = cv2.boundingRect(contour)
        u, v = x + 165 + w, y + 350
        if (290 <= u <= 308 and 372 <= v <= 392 and height >= 54 and w >= 45
                and cv2.contourArea(contour) >= 1200):
            return u, v
    return None


def _sweep(image: np.ndarray, x: int, y: int) -> bytes:
    """Mark the visible part of the unloaded fingertip path on a separate lower-right crop."""
    # Measured from empty closes on this wrist mount. The tip crosses the
    # field of view near row 380. Farther open, the moving jaw is off camera.
    crop = image[240:, 160:].copy()
    x, y = x - 160, y - 240
    cyan, yellow, ink = (240, 240, 0), (0, 221, 255), (25, 25, 25)
    for color, width in ((ink, 4), (yellow, 2)):
        for u in range(x + 14, crop.shape[1] - 12, 18):
            cv2.line(crop, (u, y), (u + 8, y), color, width, cv2.LINE_AA)
        for u in (x + 32, x + 170, x + 306):
            cv2.polylines(crop, [np.int32([(u + 8, y - 7), (u, y), (u + 8, y + 7)])],
                          False, color, width, cv2.LINE_AA)
    for color, width in ((ink, 4), (cyan, 2)):
        cv2.circle(crop, (x, y), 9, color, width, cv2.LINE_AA)
    return cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def guide(jpeg: bytes, arm: dict) -> WristGuide | None:
    """Show where the moving finger passes. Image overlap alone cannot establish depth."""
    pose = arm.get("tool") or {}
    if not jpeg or arm["gripper_opening"] < .56 or "quaternion" not in pose or pose["position"][2] > .16:
        return None
    rotation = Rotation.from_quat(pose["quaternion"]).as_matrix()
    if rotation[2, 2] > -.5:
        return None
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    tip = _fixed_tip(image) if image is not None else None
    if tip is None:
        return None
    text = ("wrist_sweep is a crop of this wrist frame. Yellow shows the approximate path of the "
            f"white fingertip toward the fixed tip (cyan, {tip} in the full wrist image). "
            "Check that material crosses the path at finger depth using the stand view.")
    # Image axes rotate with the wrist. Only offer planar directions for steep approaches.
    if rotation[2, 2] <= -.75:
        right, down = np.round(rotation[:2, :2].T, 2).tolist()
        text += (f" At hover with orientation fixed, tool motion in world XY {right} shifts "
                 f"a stationary object's image roughly right, {down} down.")
    return WristGuide(text, _sweep(image, *tip))
