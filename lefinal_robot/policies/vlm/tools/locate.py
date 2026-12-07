"""locate: Astra points at a pixel in the stand image; we return the robot-frame point.

Uses the calibrated stand camera (robot.sensing): the ray through the pixel meets the
horizontal plane at the given height above the table. The reply includes the stand image
with the pixel marked so Astra can check it pointed at the right thing.
"""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np
from hebbian_rua import RobotToolCall, RobotToolResult, RobotToolSpec

from lefinal_robot.robot.sensing.camera_model import CameraModel

NAME = "locate"

SPEC = RobotToolSpec(
    name=NAME,
    description=(
        "Find where a point you see in the stand camera image is in the robot world frame, given how "
        "high above the table that point is. Give the pixel (x_px from the left edge, y_px from the top "
        "edge) in the most recent stand image you received, and height_m: how far that pixel's point is "
        "above the table (0 if you point at where an object meets the table; the object's height if you "
        "point at the centre of its top face). Returns the world position (metres) from the calibrated "
        "stand camera and the stand image with your point marked so you can check you pointed at the "
        "right place. Use it before moving to an object, then refine with the wrist camera."),
    parameters_schema={
        "type": "object", "additionalProperties": False, "required": ["x_px", "y_px", "height_m"],
        "properties": {
            "x_px": {"type": "number", "description": "Pixel column in the latest stand image"},
            "y_px": {"type": "number", "description": "Pixel row in the latest stand image"},
            "height_m": {"type": "number", "description": "Height of that point above the table, metres"},
            "label": {"type": "string", "description": "What you are pointing at"},
        }},
)


async def locate(station, camera_model: CameraModel, seen_size: tuple[int, int] | None,
                 call: RobotToolCall) -> RobotToolResult:
    """Pixel in the stand image Astra last saw + height above the table -> robot-frame point, with a marked image."""
    try:
        args = dict(call.arguments) if isinstance(call.arguments, Mapping) else {}
        u, v, height = float(args["x_px"]), float(args["y_px"]), float(args["height_m"])
        model = camera_model
        seen_w, seen_h = seen_size or (model.width, model.height)
        point = model.pixel_to_plane(u * model.width / seen_w, v * model.height / seen_h, height)
        frame = await station.camera_jpeg("stand")
        jpeg = frame if isinstance(frame, (bytes, bytearray)) else frame.jpeg
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        centre = (round(u * image.shape[1] / seen_w), round(v * image.shape[0] / seen_h))
        cv2.drawMarker(image, centre, (0, 0, 255), cv2.MARKER_CROSS, 40, 2)
        cv2.circle(image, centre, 14, (0, 0, 255), 2)
        marked = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        text = (f"{args.get('label', 'point')}: world x={point[0]:.3f} m, y={point[1]:.3f} m, z={point[2]:.3f} m "
                f"(calibration median error {100 * model.holdout_error_m:.1f} cm). The stand image below marks "
                f"the pixel you gave with a red cross; if it is not on the intended point, call again.")
        data = {"x": point[0], "y": point[1], "z": point[2], "pixel": [u, v], "height_m": height}
        return RobotToolResult(call, text, is_error=False, data=data, cameras={"stand_marked": marked})
    except Exception as error:
        return RobotToolResult(call, f"locate failed: {error}", is_error=True, data=str(error))
