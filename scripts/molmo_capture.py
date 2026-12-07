"""Storage shared by the demo recorder, labeler and Molmo exporter."""
import json

import cv2
import numpy as np

FPS = 30
SIZE = 224


def episode_folder(root, index):
    return root / "compact" / f"episode_{index:06d}"


def episode_indices(root):
    old = root / "meta/episodes.jsonl"
    indices = [json.loads(line)["episode_index"] for line in old.read_text().splitlines()] if old.exists() else []
    indices.extend(int(p.name.removeprefix("episode_")) for p in (root / "compact").glob("episode_*") if p.is_dir())
    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate episode index in recording directory")
    return sorted(indices)


def aligned_indices(observation, command, camera):
    clocks = [np.asarray(t, dtype=np.int64) for t in (observation, command, camera)]
    if any(len(t) < 2 or np.any(np.diff(t) <= 0) for t in clocks):
        raise ValueError("Each capture clock needs at least two increasing timestamps")
    start = max(t[0] for t in clocks)
    end = min(clocks[0][-1], clocks[2][-1])
    if end <= start:
        raise ValueError("No shared capture interval")
    grid = start + np.rint(np.arange((end - start) * FPS // 10**9 + 1) * 1e9 / FPS).astype(np.int64)
    return [np.searchsorted(t, grid, side="right") - 1 for t in clocks]


def joint_scale(names, calibration):
    motors = [calibration[name.removesuffix(".pos")] for name in names]
    if any(m["drive_mode"] or m["range_min"] >= m["range_max"] for m in motors):
        raise ValueError("Unsupported follower calibration")
    scale = np.array([m["range_max"] - m["range_min"] for m in motors]) * 360 / (4095 * 200)
    scale[-1] = 1
    return scale


def encode_frame(rgb):
    small = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError("Could not encode camera frame")
    return png


def save_aligned(folder, stand, wrist, observation, command, camera, states, actions, names, scale):
    oi, ai, wi = aligned_indices(observation, command, camera)
    folder.mkdir()
    values = {key: (np.asarray(rows)[indices] * scale).astype(np.float32)
              for key, rows, indices in (("state", states, oi), ("action", actions, ai))}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Invalid joint readings")
    np.savez(folder / "joints.npz", names=names, **values)
    # FFV1 preserves the exact RGB pixels and lets ffplay show both training views directly.
    writer = cv2.VideoWriter(str(folder / "views.mkv"), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"FFV1"),
                             FPS, (2 * SIZE, SIZE))
    if not writer.isOpened():
        raise OSError("Could not open lossless FFV1 video writer")
    try:
        for i, j in zip(oi, wi):
            views = [cv2.imdecode(frames[k], cv2.IMREAD_COLOR) for frames, k in ((stand, i), (wrist, j))]
            writer.write(cv2.hconcat(views))
    finally:
        writer.release()
    # OpenCV's writer does not report per-frame write failures (e.g. a full disk).
    if sum(1 for _ in read_views(folder)) != len(oi):
        raise OSError("Saved video length differs from joint data")


def read_views(folder):
    capture = cv2.VideoCapture(str(folder / "views.mkv"), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open recorded views in {folder}")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape != (SIZE, 2 * SIZE, 3):
                raise ValueError(f"Invalid video dimensions in {folder}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            yield rgb[:, :SIZE], rgb[:, SIZE:]
    finally:
        capture.release()
