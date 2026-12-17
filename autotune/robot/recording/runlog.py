"""Everything one run did, in one folder, on one clock (Unix ns).

data/autotune/runs/<time>-<task>/
  meta.json            task, controllers, RUA profile, stand calibration
  turns.jsonl          Astra: one line per model turn (reasoning summary, calls, usage)
  turn-NNNN/           Astra: request.json (images as files) and response.json
  intents.jsonl        Astra demonstration intents and planned steps, written before execution
  sequence_verdicts.jsonl  training reviews keyed by the Astra tool call ID
  tools.jsonl          every action with its sub-goal and start/end time (Astra tool calls,
                       VLA attempts); data.label segments runs from these lines
  vla.jsonl            VLA: one line per chunk (observation, chunk, what was streamed)
  frames/, frames.jsonl, state.jsonl, commands.jsonl, recording.json   SessionRecorder
  controller-*.jsonl   the slice of RUA's 50 Hz controller trace written during the run
  outcome.json, final-<camera>.jpg
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from collections.abc import Sequence
from datetime import datetime
from itertools import count
from pathlib import Path

import cv2
import numpy as np

from autotune.paths import PROFILE, RUNS, STAND_CALIBRATION, station_trace_dirs
from autotune.robot.recording.recorder import SessionRecorder
from autotune.robot.station.trace_clock import trace_anchor_ns
from autotune.robot.units import GRIPPER_CENTER


def _jpeg(data) -> bytes:
    return data if isinstance(data, (bytes, bytearray)) else data.jpeg


class RunLog:
    def __init__(self, task: str, controllers: Sequence[str], cameras: Sequence[str], root: Path = RUNS) -> None:
        slug = re.sub(r"[^a-z0-9]+", "-", task.lower()).strip("-")[:40]
        self.dir = Path(root) / f"{datetime.now():%Y%m%d-%H%M%S}-{slug}"
        self.dir.mkdir(parents=True)
        self.started = time.time()
        self.cameras = list(cameras)
        self.last_stand_size: tuple[int, int] | None = None  # size of the stand image Astra last saw
        self.recorder: SessionRecorder | None = None
        self._tools = (self.dir / "tools.jsonl").open("a")
        self._trace_offsets = {p: p.stat().st_size for d in station_trace_dirs() for p in d.glob("controller-*-trace.jsonl")}
        self._trace_path: Path | None = None
        self._trace_anchor_ns: int | None = None
        self._trace_last_ns: int | None = None
        self.write("meta.json", {
            "task": task, "controllers": list(controllers), "cameras": self.cameras,
            "started": datetime.now().isoformat(timespec="seconds"), "rua_profile": PROFILE.read_text(),
            "gripper_encoder_center": GRIPPER_CENTER,
            "calibration": json.loads(STAND_CALIBRATION.read_text()) if STAND_CALIBRATION.exists() else None,
        })

    def write(self, name: str, data: object) -> Path:
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str))
        return path

    def append(self, name: str, record: dict) -> None:
        with (self.dir / name).open("a") as f:
            f.write(json.dumps({"t_ns": time.time_ns(), **record}, default=str) + "\n")

    # ---- actions (both controllers)

    def action(self, *, name: str, subgoal: str | None, started_ns: int, finished_ns: int, text: str,
               is_error: bool, arguments: object = None, data: object = None, controller: str) -> None:
        if subgoal:
            print(f"   [{controller}] subgoal: {subgoal}", flush=True)
        self._tools.write(json.dumps({
            "t": round(time.time() - self.started, 2), "t_ns": time.time_ns(), "controller": controller,
            "started_ns": started_ns, "finished_ns": finished_ns, "subgoal": subgoal, "name": name,
            "arguments": arguments, "is_error": is_error, "text": text, "data": data}, default=str) + "\n")
        self._tools.flush()

    # ---- Astra model turns

    def save_request(self, turn: int, instructions: str | None, items: Sequence[object]) -> None:
        """Model input for one turn; images go to files, the JSON keeps references."""
        folder = self.dir / f"turn-{turn:04d}"
        folder.mkdir(exist_ok=True)
        counter = count(1)

        def strip(node, camera=None):
            if isinstance(node, dict):
                url = node.get("image_url")
                if node.get("type") == "input_image" and isinstance(url, str) and url.startswith("data:image/jpeg;base64,"):
                    jpeg = base64.b64decode(url.split(",", 1)[1])
                    name = f"image-{next(counter):02d}{'-' + camera if camera else ''}.jpg"
                    (folder / name).write_bytes(jpeg)
                    if camera == "stand":
                        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                        self.last_stand_size = (image.shape[1], image.shape[0])
                    return {**node, "image_url": name}
                return {k: strip(v, camera) for k, v in node.items()}
            if isinstance(node, list):
                out, cam = [], camera
                for part in node:
                    if isinstance(part, dict) and part.get("type") == "input_text" and str(part.get("text", "")).startswith("Camera: "):
                        cam = part["text"].removeprefix("Camera: ")
                    out.append(strip(part, cam))
                return out
            return node

        record = {"turn": turn, "items": strip(json.loads(json.dumps(list(items), default=str)))}
        if instructions is not None:
            record["instructions"] = instructions
        (folder / "request.json").write_text(json.dumps(record, indent=2))

    def save_response(self, turn: int, response, seconds: float) -> None:
        data = response.model_dump(mode="json")
        data["_latency_seconds"] = seconds
        (self.dir / f"turn-{turn:04d}" / "response.json").write_text(json.dumps(data, indent=2))
        summary = [s.get("text") for o in data.get("output", []) if o.get("type") == "reasoning"
                   for s in (o.get("summary") or [])]
        calls = [{"name": o["name"], "arguments": o.get("arguments")} for o in data.get("output", [])
                 if o.get("type") == "function_call"]
        self.append("turns.jsonl", {"t": round(time.time() - self.started, 2), "turn": turn,
                                    "latency_s": round(seconds, 2), "reasoning_summary": summary,
                                    "text": data.get("output_text"), "calls": calls, "usage": data.get("usage")})
        for text in summary:
            print(f"[turn {turn}] thinking: {text}", flush=True)
        for call in calls:
            print(f"[turn {turn}] -> {call['name']} {call['arguments']}", flush=True)

    # ---- lifecycle

    async def start_recording(self, station) -> None:
        self.recorder = SessionRecorder(station, self.dir, self.cameras)
        await self.recorder.start()

    async def require_trace(self, station, timeout_s: float = 3.) -> None:
        """RUA buffers writes and only records enabled cycles. Check before the first task command."""
        async with asyncio.timeout(timeout_s):
            names = {trace.name for trace in await station.list_traces()}
        paths = [d / name for d in station_trace_dirs() for name in names
                 if re.fullmatch(r"controller-\d+-trace\.jsonl", name) and (d / name).is_file()]
        since = time.time_ns()
        anchors = {}
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            for path in paths:
                if path.stat().st_size <= self._trace_offsets.get(path, 0):
                    continue
                # A buffered tail from an earlier session can flush on enable.
                # Start on the first complete record from this session.
                if path not in anchors:
                    anchors[path] = trace_anchor_ns(path)
                anchor = anchors[path]
                with path.open("rb") as src:
                    src.seek(self._trace_offsets.get(path, 0))
                    while line := src.readline():
                        if not line.endswith(b"\n"):
                            break
                        try:
                            row = json.loads(line)
                            stamp = anchor + int(row["seconds"] * 1e9)
                            valid = (since <= stamp <= time.time_ns() and len(row["positions"]) == 5
                                     and len(row["command"]) == 5)
                        except (ValueError, OverflowError, KeyError, TypeError):
                            valid = False
                        if valid:
                            self._trace_path = path
                            self._trace_anchor_ns = anchor
                            self.write("trace_clock.json", {"source": path.name, "anchor_ns": anchor,
                                                           "offset_ns": anchor - int(path.name.split("-")[1])})
                            self._trace_offsets[path] = src.tell() - len(line)
                            self._copy_traces()
                            print(f"Controller trace active: {path.name}", flush=True)
                            return
                        self._trace_offsets[path] = src.tell()
            await asyncio.sleep(.1)
        raise RuntimeError("No fresh controller trace after enabling. Check RUA_WORK_DIR and restart "
                           "the idle station with bash autotune/deploy/laptop/station.sh restart.")

    def checkpoint(self) -> None:
        """Make all samples so far available to the cleaner while recording continues."""
        if self.recorder is not None:
            self.recorder.flush()
        self._copy_traces()
        if self._trace_path and self._trace_stalled(time.time_ns()):
            raise RuntimeError("Controller trace stalled during recording. Stopping before export.")

    def _trace_stalled(self, end_ns: int) -> bool:
        # Normal buffered writes trail the sampler by a fraction of a second.
        return self._trace_last_ns is None or end_ns - self._trace_last_ns > 1_000_000_000

    def _copy_traces(self) -> None:
        paths = [self._trace_path] if self._trace_path else [
            p for d in station_trace_dirs() for p in d.glob("controller-*-trace.jsonl")]
        for path in paths:
            start = self._trace_offsets.get(path, 0)
            if path.stat().st_size <= start:
                continue
            with path.open("rb") as src:
                src.seek(start)
                data = src.read()
            # A checkpoint can split a JSON record. Leave its partial tail for the next copy.
            size = data.rfind(b"\n") + 1
            if size:
                # The cleaner reads the Unix anchor from the run-local filename.
                # Keep the original rows and the same anchor across all checkpoints.
                name = (f"controller-{self._trace_anchor_ns}-trace.jsonl"
                        if self._trace_anchor_ns is not None else path.name)
                with (self.dir / f"controller-{name}").open("ab") as dst:
                    dst.write(data[:size])
                self._trace_offsets[path] = start + size
                if self._trace_anchor_ns is not None:
                    last = data[data.rfind(b"\n", 0, size - 1) + 1:size]
                    self._trace_last_ns = self._trace_anchor_ns + int(json.loads(last)["seconds"] * 1e9)

    async def finish(self, station, outcome: dict) -> None:
        if self.recorder is not None:
            outcome["recording"] = await self.recorder.stop()
        for camera in self.cameras:
            try:
                (self.dir / f"final-{camera}.jpg").write_bytes(_jpeg(await station.camera_jpeg(camera)))
            except Exception as error:  # a missing frame must not lose the log
                outcome[f"final_{camera}_error"] = str(error)
        try:
            self._copy_traces()
            if self._trace_path and self._trace_stalled(outcome["recording"]["end_ns"]):
                outcome["trace_error"] = "Controller trace stopped before the recording ended"
        except (OSError, ValueError, KeyError, TypeError) as error:
            outcome["trace_error"] = f"Controller trace unavailable: {error}"
        if "trace_error" in outcome:
            print(f"{outcome['trace_error']}. Skipping automatic export.", flush=True)
        outcome["duration_s"] = round(time.time() - self.started, 1)
        self.write("outcome.json", outcome)
        self._tools.close()
        print(f"Run log: {self.dir}", flush=True)
