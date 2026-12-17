from contextlib import nullcontext
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autotune.robot.station import check_wrist_fps as wrist


def test_capture_rate_ignores_duplicate_frames_and_occasional_missed_polls():
    frames = [0, 0, 1, 2, 2, 3, 4, 6, 7, 8, 9, 10]
    assert wrist.capture_fps([round(n * 1e9 / 15) for n in frames]) == pytest.approx(15)


def test_stale_camera_is_not_a_valid_rate():
    with pytest.raises(ValueError, match="Too few fresh"):
        wrist.capture_fps([123] * 100)


@pytest.mark.parametrize("fps", [15, 30])
def test_verifies_actual_wrist_timestamps(monkeypatch, fps):
    frames = iter(range(1, 25))

    jpeg = cv2.imencode(".jpg", np.zeros((16, 16, 3), np.uint8))[1].tobytes()

    def snapshot(request, timeout):
        assert request == "http://localhost:8792/cameras/wrist"
        timestamp = str(round(next(frames) * 1e9 / fps))
        monkeypatch.setattr(wrist.time, "time_ns", lambda: int(timestamp))
        return nullcontext(SimpleNamespace(read=lambda: jpeg, headers={"x-captured-at-unix-ns": timestamp}))

    monkeypatch.setattr(wrist, "urlopen", snapshot)
    monkeypatch.setattr(wrist.time, "sleep", lambda _: None)
    if fps == 15:
        wrist.verify("http://localhost:8792/", 15)
    else:
        with pytest.raises(ValueError, match="rate mismatch"):
            wrist.verify("http://localhost:8792/", 15)


@pytest.mark.parametrize("fault", ["solid-green", "Stale", "gap"])
def test_bad_capture_fails_even_with_good_median_rate(monkeypatch, fault):
    indices = iter(range(1, 16))

    def snapshot(request, timeout):
        index = next(indices)
        bad = index == 15
        timestamp = 66_666_667 * index
        if bad and fault == "gap":
            timestamp += 300_000_000
        now = timestamp + (300_000_000 if bad and fault == "Stale" else 0)
        monkeypatch.setattr(wrist.time, "time_ns", lambda: now)
        color = (1, 135, 0) if bad else (120, 120, 120)
        jpeg = cv2.imencode(".jpg", np.full((16, 16, 3), color, np.uint8))[1].tobytes()
        return nullcontext(SimpleNamespace(read=lambda: jpeg, headers={"x-captured-at-unix-ns": timestamp}))

    monkeypatch.setattr(wrist, "urlopen", snapshot)
    monkeypatch.setattr(wrist.time, "sleep", lambda _: None)
    with pytest.raises(ValueError, match=fault):
        wrist.verify("http://localhost:8792", 15)
