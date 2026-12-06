"""Record both policy camera feeds and events on the same rollout clock."""

import csv
import json
import time
from contextlib import ExitStack, contextmanager
from threading import Event, Lock, Thread

import cv2
import numpy as np


class RolloutRecording:
    def __init__(self, folder, fps):
        self.folder = folder
        self.fps = fps
        self.start = time.perf_counter()
        self.lock = Lock()
        self.end = None

    def event(self, event, *, at=None, **details):
        with self.lock:
            elapsed = (time.perf_counter() if at is None else at) - self.start
            row = dict(event=event, time_s=elapsed, video_frame=int(elapsed * self.fps), **details)
            with (self.folder / "events.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")

    @contextmanager
    def video(self, cameras, shutdown):
        stopped = Event()
        errors = []
        with ExitStack() as files:
            writers = {}
            for name, cam in cameras.items():
                path = self.folder / f"{name}.mp4"
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         self.fps, (cam.width, cam.height))
                files.callback(writer.release)
                if not writer.isOpened():
                    raise OSError(f"Cannot open video writer for {path}")
                writers[name] = writer
            stream = files.enter_context((self.folder / "video_frames.csv").open("w", newline=""))
            frames = csv.writer(stream)
            frames.writerow(["frame", "time_s", *[f"{name}_capture_s" for name in cameras]])

            def record():
                try:
                    self._write_frames(cameras, writers, frames, stopped)
                except Exception as exc:
                    errors.append(exc)
                    shutdown.set()

            self.event("rollout_started", at=self.start, fps=self.fps)
            worker = Thread(target=record, name="rollout-video")
            worker.start()
            try:
                yield
            finally:
                self.end = time.perf_counter()
                stopped.set()
                worker.join()
                self.event("rollout_ended", at=self.end)
                if errors:
                    raise RuntimeError("Rollout video recording failed") from errors[0]

    def _write_frames(self, cameras, writers, frames, stopped):
        images = {name: np.zeros((cam.height, cam.width, 3), np.uint8) for name, cam in cameras.items()}
        stamps = dict.fromkeys(cameras)
        index = 0
        def write_tick():
            for name, writer in writers.items():
                writer.write(images[name])
            frames.writerow([index, index / self.fps,
                             *[None if t is None else t - self.start for t in stamps.values()]])

        while True:
            now = self.end if self.end is not None else time.perf_counter()
            target = int((now - self.start) * self.fps)
            # Keep both videos on the rollout clock if the writer wakes up late.
            while index < target:
                write_tick()
                index += 1
            if index == target:
                for name, cam in cameras.items():
                    with cam.frame_lock:
                        rgb, stamp = cam.latest_frame, cam.latest_timestamp
                    if rgb is not None and stamp is not None and stamp <= now and stamp != stamps[name]:
                        images[name] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        stamps[name] = stamp
                write_tick()
                index += 1
            if stopped.is_set() and index > int((self.end - self.start) * self.fps):
                return
            stopped.wait(max(0, self.start + index / self.fps - time.perf_counter()))
