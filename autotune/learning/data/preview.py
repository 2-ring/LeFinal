"""Render a cleaned episode (clean/timeline.npz) as an MP4: stand | wrist, with segment,
time and gripper overlaid. Usage: .venv/bin/python -m autotune.learning.data.preview <run folder>"""
import sys
from pathlib import Path
import cv2
import numpy as np

from autotune.robot.recording.frames import read_bgr

def render(run: Path) -> Path:
    z = np.load(run / "clean" / "timeline.npz")
    if len(z["t_ns"]) == 0:
        raise SystemExit(f"{run}: the cleaned timeline is empty (no motion kept)")
    out = run / "clean" / "episode.mp4"
    writer = None
    t0 = z["t_ns"][0]
    for i in range(len(z["t_ns"])):
        stand = read_bgr(run / str(z["frame_stand"][i]))
        wrist = read_bgr(run / str(z["frame_wrist"][i]))
        if stand is None or wrist is None:
            raise FileNotFoundError(f"missing frame at tick {i} in {run}")
        h = 360
        stand = cv2.resize(stand, (int(stand.shape[1] * h / stand.shape[0]), h))
        wrist = cv2.resize(wrist, (int(wrist.shape[1] * h / wrist.shape[0]), h))
        frame = np.hstack([stand, wrist])
        label = (f"segment {int(z['segment'][i]) + 1}  |  t={(z['t_ns'][i] - t0) / 1e9:5.1f}s (real time)  |  "
                 f"gripper {z['state_gripper'][i]:.2f}")
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(frame, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 30, (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    writer.release()
    return out

if __name__ == "__main__":
    print(render(Path(sys.argv[1])))
