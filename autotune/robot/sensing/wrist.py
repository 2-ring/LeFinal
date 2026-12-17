"""Content checks shared by the station snapshots and Astra's lease captures."""

import cv2
import numpy as np

MAX_WRIST_AGE_NS = 250_000_000


def wrist_frame_problem(frame: np.ndarray | bytes | bytearray | None) -> str | None:
    """Reject decoder failures without rejecting a scene containing a green object."""
    if isinstance(frame, (bytes, bytearray)):
        frame = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR) if frame else None
    if frame is None or not frame.size:
        return "invalid wrist image"

    # A stalled capture can return a valid JPEG filled with BGR (1, 135, 0).
    # Allow for JPEG noise and a small strip of real pixels left in a broken frame.
    b, g, r, _ = cv2.mean(frame)
    if g - max(b, r) >= 40:
        near_mean = cv2.inRange(frame, (b - 8, g - 8, r - 8), (b + 8, g + 8, r + 8))
        if cv2.countNonZero(near_mean) >= .98 * near_mean.size:
            return "solid-green wrist image"
    return None
