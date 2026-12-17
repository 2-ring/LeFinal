"""Verify native wrist capture timing without opening a second camera client."""
import argparse
import statistics
import time
from urllib.request import urlopen

from autotune.robot.sensing.wrist import MAX_WRIST_AGE_NS, wrist_frame_problem


def capture_fps(timestamps):
    # Polls can see a repeated frame or miss one. Use typical capture spacing.
    gaps = [b - a for a, b in zip(timestamps, timestamps[1:]) if b > a]
    if len(gaps) < 8:
        raise ValueError("Too few fresh wrist frames to measure FPS")
    return 1e9 / statistics.median(gaps)


def verify(url, expected, seconds=None):
    """Check the actual JPEG feed. A restarted USB camera can timestamp green frames."""
    endpoint = url.rstrip("/") + "/cameras/wrist"
    times = []
    deadline = time.monotonic() + (3 if seconds is None else seconds)
    while time.monotonic() < deadline and (seconds is not None or len(times) < 24):
        with urlopen(endpoint, timeout=1) as response:
            timestamp = int(response.headers.get("x-captured-at-unix-ns", "0"))
            age = time.time_ns() - timestamp
            if not timestamp or not 0 <= age <= MAX_WRIST_AGE_NS:
                detail = f"{age / 1e6:.0f} ms old" if timestamp else "no capture time"
                raise ValueError(f"Stale or undated wrist frame ({detail}). Check the wrist USB connection.")
            if not times or timestamp != times[-1]:
                if times and not 0 < timestamp - times[-1] <= MAX_WRIST_AGE_NS:
                    gap = (timestamp - times[-1]) / 1e6
                    raise ValueError(f"Wrist capture gap of {gap:.0f} ms. Check the wrist USB connection.")
                if problem := wrist_frame_problem(response.read()):
                    raise ValueError(f"{problem}. Check the wrist USB connection.")
                times.append(timestamp)
        time.sleep(0.02)
    actual = capture_fps(times)
    gap_ms = max(b - a for a, b in zip(times, times[1:])) / 1e6
    print(f"Wrist camera measured {actual:.2f} FPS (requested {expected}), "
          f"{len(times)} valid frames, longest observed gap {gap_ms:.0f} ms")
    if abs(actual - expected) > 0.05 * expected:
        raise ValueError("Wrist capture rate mismatch. Check station.log and the RUA version.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("fps", type=int)
    parser.add_argument("--seconds", type=float, help="Monitor continuously for this many seconds")
    args = parser.parse_args()
    try:
        verify(args.url, args.fps, args.seconds)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Wrist camera check failed: {error}\n")
