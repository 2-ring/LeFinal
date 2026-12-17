"""MolmoAct2 over LeRobot 0.7 remote inference: observation features in, action chunk out.

One admitted CHUNK session per deployment (the server allows one client at a time). infer()
blocks (~200-300 ms warm through the Oscar relay; ~1 s cold), so callers use `in_daemon_thread`
with a timeout: a hung relay then fails the attempt instead of hanging it (or Ctrl-C).
A chunk is (30, 6): 1 s at 30 Hz, LeRobot midpoint degrees + gripper percent.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import uuid
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from autotune.policies.vla.controller import VLAConfig


async def in_daemon_thread(fn, *args, timeout: float):
    """Run a blocking call in a daemon thread; raise TimeoutError after `timeout` seconds.

    Unlike asyncio.to_thread, an abandoned call cannot keep the process alive at exit."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def run() -> None:
        try:
            result = fn(*args)
        except BaseException as error:
            loop.call_soon_threadsafe(lambda e=error: future.done() or future.set_exception(e))
        else:
            loop.call_soon_threadsafe(lambda r=result: future.done() or future.set_result(r))

    threading.Thread(target=run, daemon=True, name=getattr(fn, "__name__", "blocking-call")).start()
    return await asyncio.wait_for(future, timeout)


class MolmoClient:
    """Blocking LeRobot remote-inference client for one admitted CHUNK session."""

    def __init__(self, cfg: "VLAConfig") -> None:
        from lerobot.inference import RemoteInferenceConfig
        from lerobot.policies.chunk import ExecutionMode
        from lerobot.remote_inference.client import RemoteClient

        self.cfg = cfg
        self._mode = ExecutionMode.CHUNK
        remote = RemoteInferenceConfig(endpoint=cfg.endpoint, deployment=cfg.deployment, semantics=cfg.semantics,
                                       encoding=cfg.encoding, chunk_merge="append",
                                       handshake_timeout_s=cfg.connect_timeout_s,
                                       action_timeout_s=cfg.infer_timeout_s)
        self.client = RemoteClient.connect(remote)
        try:
            self.artifact_identity = self.client.artifact_identity
            caps = self.client.capabilities
            self.client.admit(features=caps.features, action_feature=caps.action_feature, semantics=cfg.semantics,
                              action_interval=caps.action_interval, mode=self._mode)
        except Exception:
            with contextlib.suppress(Exception):
                self.client.close()
            raise

    def chunk(self, features: dict[str, np.ndarray], task: str, capture_time: float) -> np.ndarray:
        from lerobot.inference.contracts import ObservationSnapshot
        from lerobot.inference.execution import ChunkRequest
        from lerobot.policies.rtc.action_queue import QueueSnapshot

        c = self.client
        observation = ObservationSnapshot(features=features, capture_time=capture_time, task=task,
                                          observation_id=uuid.uuid4().hex)
        request = ChunkRequest(observation, QueueSnapshot(c.generation, 0, 0, None, None, ()), uuid.uuid4().hex,
                               c.generation, self._mode, 0, time.monotonic())
        return c.infer(request).canonical_actions.numpy()  # (steps, 6) LeRobot degrees + gripper %

    def close(self) -> None:
        self.client.close()
