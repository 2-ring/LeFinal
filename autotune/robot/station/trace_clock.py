"""Map RUA's monotonic controller seconds to Unix time after laptop sleep."""

import json
import re
import sys
import time
from pathlib import Path


def unix_minus_monotonic_ns() -> int:
    return time.time_ns() - time.monotonic_ns()


def save_clock(directory: Path, started_ns: int) -> None:
    """Bind the startup clock reading to the new station trace only."""
    traces = [p for p in directory.glob("controller-*-trace.jsonl")
              if (match := re.fullmatch(r"controller-(\d+)-trace\.jsonl", p.name))
              and int(match[1]) >= started_ns]
    if len(traces) != 1:
        raise RuntimeError(f"Expected one new controller trace in {directory}, found {len(traces)}")
    (directory.parent / "controller-clock.json").write_text(json.dumps({
        "trace": traces[0].name, "unix_minus_monotonic_ns": unix_minus_monotonic_ns(),
    }))


def trace_anchor_ns(path: Path) -> int:
    anchor = int(path.name.split("-")[1])
    try:
        clock = json.loads((path.parent.parent / "controller-clock.json").read_text())
    except FileNotFoundError:
        return anchor  # Stations launched directly have no startup clock reading.
    if clock["trace"] != path.name:
        return anchor
    # Sleep advances wall time while the controller clock pauses. Never estimate
    # this difference from buffered writes, which could make old data look live.
    return anchor + unix_minus_monotonic_ns() - clock["unix_minus_monotonic_ns"]


if __name__ == "__main__":
    save_clock(Path(sys.argv[1]), int(sys.argv[2]))
