"""Exercise buffered controller output without connecting to hardware."""
import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from autotune.learning.data.clean import load_trace
from autotune.robot.recording import runlog
from autotune.robot.station import trace_clock


def record(seconds):
    return json.dumps(dict(seconds=seconds, positions=[.1] * 5, command=[.2] * 5)) + "\n"


def setup_trace(monkeypatch, tmp_path, sleep_ns):
    directory = tmp_path / "controller"
    directory.mkdir()
    anchor = time.time_ns() - 10_000_000_000 - sleep_ns
    trace = directory / f"controller-{anchor}-trace.jsonl"
    trace.write_text(record(1) + record(2)[:20])
    if sleep_ns:
        monkeypatch.setattr(trace_clock, "unix_minus_monotonic_ns", lambda: 100)
        trace_clock.save_clock(directory, anchor - 1)
        monkeypatch.setattr(trace_clock, "unix_minus_monotonic_ns", lambda: 100 + sleep_ns)
    monkeypatch.setattr(runlog, "station_trace_dirs", lambda: [directory])
    log = runlog.RunLog("test", ["astra"], [], root=tmp_path)
    station = SimpleNamespace(list_traces=AsyncMock(return_value=[SimpleNamespace(name=trace.name)]))
    return log, station, trace, anchor


@pytest.mark.parametrize("sleep_ns", [0, 48_800_000_000])
def test_only_fresh_complete_samples_from_serving_station(monkeypatch, tmp_path, sleep_ns):
    log, station, trace, anchor = setup_trace(monkeypatch, tmp_path, sleep_ns)

    async def run():
        check = asyncio.create_task(log.require_trace(station, timeout_s=1))
        await asyncio.sleep(.02)
        sample_ns = time.time_ns()
        now = (sample_ns - anchor - sleep_ns) / 1e9
        other = trace.parent / f"controller-{anchor+1}-trace.jsonl"
        other.write_text(record((sample_ns - anchor - 1) / 1e9))
        assert trace_clock.trace_anchor_ns(other) == anchor + 1
        with trace.open("a") as f:
            f.write(record(2)[20:] + record(3) + record(now) + record(now + .02)[:12])
        await check
        log.checkpoint()
        assert len(load_trace(log.dir)[0]) == 1
        with trace.open("a") as f:
            f.write(record(now + .02)[12:] + record(now + .04))
        log.checkpoint()
        log.checkpoint()
        stamps, _, _ = load_trace(log.dir)
        assert len(stamps) == 3
        assert abs(stamps[0] - sample_ns) <= 1
        assert json.loads((log.dir / "trace_clock.json").read_text())["offset_ns"] == sleep_ns
        assert (stamps[-1] - stamps[0]) / 1e6 == pytest.approx(40)
        assert len(list(log.dir.glob("controller-*.jsonl"))) == 1
        log.recorder = SimpleNamespace(stop=AsyncMock(return_value={"end_ns": int(stamps[-1]) + 2_000_000_000}))
        outcome = {}
        await log.finish(station, outcome)
        assert "trace_error" in outcome

    asyncio.run(run())


@pytest.mark.parametrize("sleep_ns", [0, 48_800_000_000])
def test_stale_trace_blocks_start_even_if_buffered_data_arrives(monkeypatch, tmp_path, sleep_ns):
    log, station, trace, _ = setup_trace(monkeypatch, tmp_path, sleep_ns)
    with trace.open("a") as f:
        f.write(record(2)[20:] + record(3))
    with pytest.raises(RuntimeError, match="No fresh controller trace"):
        asyncio.run(log.require_trace(station, timeout_s=.05))
    asyncio.run(log.finish(station, {}))
    assert not list(log.dir.glob("controller-*.jsonl"))
