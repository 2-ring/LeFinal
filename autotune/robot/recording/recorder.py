"""Layer 1: record a whole session, raw, on one clock (Unix nanoseconds).

Writes into a run folder:
  frames/<camera>/<capture_unix_ns>.jpg   every distinct camera frame, original JPEG bytes
  frames.jsonl                            one line per frame: camera, t_ns, file, bytes
  state.jsonl                             robot state at ~50 Hz: joints (measured, commanded),
                                          velocities, efforts, gripper opening, tool pose, mode,
                                          active command id, revision, fault/trip
  commands.jsonl                          each RUA command record when it appears and when it finishes
  recording.json                          rates, spans and counts, written on stop

Nothing here is filtered or edited; cleaning happens later from these files.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path


def _jpeg(data) -> tuple[bytes, int | None, int | None]:
    """(jpeg, capture time, retrieval-window midpoint) in Unix ns; either time may be None."""
    if isinstance(data, (bytes, bytearray)):
        return bytes(data), None, None
    captured = getattr(data, "captured_at_unix_ns", None)
    window = getattr(data, "retrieved_between_unix_seconds", None)
    retrieved = int(sum(window) / 2 * 1e9) if window else None
    return getattr(data, "jpeg", b""), int(captured) if captured else None, retrieved


class SessionRecorder:
    def __init__(self, station, folder: Path, cameras: list[str], *, state_hz: float = 50, camera_poll_hz: float = 60):
        self.station, self.folder, self.cameras = station, Path(folder), list(cameras)
        self.state_period, self.camera_period = 1 / state_hz, 1 / camera_poll_hz
        self._tasks: list[asyncio.Task] = []
        self._files: dict[str, object] = {}
        self.counts = {f"frames_{c}": 0 for c in self.cameras} | {"state": 0, "commands": 0, "camera_errors": 0}
        self.span = {"start_ns": None, "end_ns": None}

    def _open(self, name: str):
        if name not in self._files:
            self._files[name] = (self.folder / name).open("a")
        return self._files[name]

    def _line(self, name: str, record: dict) -> None:
        f = self._open(name)
        f.write(json.dumps(record, default=str) + "\n")

    async def start(self) -> None:
        for camera in self.cameras:
            (self.folder / "frames" / camera).mkdir(parents=True, exist_ok=True)
        self.span["start_ns"] = time.time_ns()
        self._tasks = [asyncio.create_task(self._camera_loop(c), name=f"record-{c}") for c in self.cameras]
        self._tasks.append(asyncio.create_task(self._state_loop(), name="record-state"))

    def flush(self) -> None:
        for f in self._files.values():
            if not f.closed:
                f.flush()

    async def stop(self) -> dict:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self.span["end_ns"] = time.time_ns()
        for f in self._files.values():
            f.close()
        seconds = (self.span["end_ns"] - self.span["start_ns"]) / 1e9
        summary = {"seconds": round(seconds, 2), **self.counts, **self.span,
                   "rates_hz": {k: round(v / seconds, 2) for k, v in self.counts.items()
                                if k.startswith("frames_") or k == "state"}}
        (self.folder / "recording.json").write_text(json.dumps(summary, indent=2))
        return summary

    async def _camera_loop(self, camera: str) -> None:
        last = None
        while True:
            started = time.monotonic()
            try:
                jpeg, captured, retrieved = _jpeg(await self.station.camera_jpeg(camera))
                key = captured if captured is not None else hash(jpeg)  # new frame = new capture time (or new bytes)
                if jpeg and key != last:
                    last = key
                    t_ns = captured or retrieved or time.time_ns()
                    source = "captured" if captured else ("retrieved" if retrieved else "polled")
                    name = f"frames/{camera}/{t_ns}.jpg"
                    await asyncio.to_thread((self.folder / name).write_bytes, jpeg)
                    self._line("frames.jsonl", {"camera": camera, "t_ns": t_ns, "t_source": source, "file": name,
                                                "bytes": len(jpeg)})
                    self.counts[f"frames_{camera}"] += 1
            except asyncio.CancelledError:
                raise
            except Exception as error:  # a dropped frame must not stop the recording
                self.counts["camera_errors"] += 1
                self._line("errors.jsonl", {"t_ns": time.time_ns(), "camera": camera, "error": repr(error)})
            await asyncio.sleep(max(0.0, self.camera_period - (time.monotonic() - started)))

    async def _state_loop(self) -> None:
        seen_commands: dict[str, str] = {}
        last_sample = None
        while True:
            started = time.monotonic()
            try:
                state = (await self.station.state()).model_dump(mode="json")
                for arm in state["arms"]:
                    sample = arm.get("sampled_unix_nano")
                    if sample == last_sample:
                        continue
                    last_sample = sample
                    tool = arm.get("tool") or {}
                    active = arm.get("active_command") or {}
                    self._line("state.jsonl", {
                        "t_ns": int(sample) if sample else time.time_ns(), "arm": arm["arm"], "mode": arm["mode"],
                        "measured_joints": arm.get("measured_joints"), "commanded_joints": arm.get("commanded_joints"),
                        "velocities": arm.get("measured_joint_velocities"), "efforts": arm.get("measured_joint_efforts"),
                        "gripper_opening": arm.get("gripper_opening"),
                        "tool_position": tool.get("position"), "tool_quaternion": tool.get("quaternion"),
                        "active_command": active.get("command_id"), "active_label": active.get("label"),
                        "revision": arm.get("revision"), "fault": arm.get("fault"), "trip": arm.get("active_trip"),
                    })
                    self.counts["state"] += 1
                    for record in (arm.get("active_command"), arm.get("last_command")):
                        if not record:
                            continue
                        key = record.get("command_id")
                        phase = (record.get("phase") or {}).get("kind")
                        if key and seen_commands.get(key) != phase:
                            seen_commands[key] = phase
                            self._line("commands.jsonl", {"t_ns": time.time_ns(), "arm": arm["arm"], **record})
                            self.counts["commands"] += 1
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self._line("errors.jsonl", {"t_ns": time.time_ns(), "source": "state", "error": repr(error)})
            await asyncio.sleep(max(0.0, self.state_period - (time.monotonic() - started)))
