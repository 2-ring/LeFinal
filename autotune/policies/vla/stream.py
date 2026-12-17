"""One RUA joint stream, fed safely from an async loop.

RUA ends a stream when goals stop arriving, so while the next chunk is computed a keep-alive
resends the current goal. Invariants:
* every send happens under one lock, and the goal and sequence number are updated together
  before the request is awaited, so a resend can never carry an older goal than the last one sent;
* the keep-alive only sends when nothing has been sent for a full period;
* a failure in the keep-alive is recorded and raised by the next send() or check().
"""

from __future__ import annotations

import asyncio
import time
import uuid

import numpy as np


class StreamRefused(RuntimeError):
    def __init__(self, message: str, *, reason: str | None = None):
        super().__init__(message)
        self.reason = reason


class JointStream:
    def __init__(self, lease, arm: str, max_joint_speed: float, period: float, on_send=None) -> None:
        self.lease, self.arm, self.max_joint_speed, self.period = lease, arm, max_joint_speed, period
        self.on_send = on_send  # called as on_send(t_ns, joints, opening) for every goal sent
        self.operation = uuid.uuid4()
        self.command_id: str | None = None
        self.is_open = False
        self._lock = asyncio.Lock()
        self._seq = 0
        self._goal: tuple[list[float], float] | None = None
        self._last_sent = 0.0
        self._error: BaseException | None = None
        self._feeder: asyncio.Task | None = None

    def check(self) -> None:
        if self._error is not None:
            raise self._error

    async def send(self, joints: np.ndarray, opening: float) -> None:
        """Open the stream with the first goal, then update it with each later goal."""
        self.check()
        await self._send([float(j) for j in joints], float(opening))
        if self._feeder is None:
            self._feeder = asyncio.create_task(self._keep_alive())

    async def _send(self, joints: list[float], opening: float) -> None:
        from hebbian_rua.client.contract.station_api import CommandRefused, StationStreamJointsCommand

        async with self._lock:
            self._goal = (joints, opening)
            if not self.is_open:
                answer = await self.lease.send(self.arm, StationStreamJointsCommand(
                    joints=joints, gripper_opening=opening, max_joint_speed=self.max_joint_speed),
                    operation_id=self.operation)
                self.is_open = not isinstance(answer, CommandRefused)
                self.command_id = next((r.record.command_id for r in getattr(answer, "records", ())
                                        if r.arm == self.arm and r.record.command.kind == "joint_stream"), None)
            else:
                self._seq += 1
                answer = await self.lease.update_stream_goal(self.operation, self._seq, joints,
                                                             gripper_opening=opening)
            self._last_sent = time.monotonic()
            if isinstance(answer, CommandRefused):
                raise StreamRefused(f"{answer.reason}: {answer.detail}", reason=answer.reason)
            if self.on_send is not None:
                self.on_send(time.time_ns(), joints, opening)

    async def _keep_alive(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.period / 2)
                if self._goal is not None and time.monotonic() - self._last_sent >= self.period:
                    await self._send(*self._goal)
        except asyncio.CancelledError:
            raise
        except BaseException as error:  # surfaced to the main loop by check()/send()
            self._error = error

    async def close(self) -> str | None:
        """Stop feeding and end the stream (the arm holds). Returns an error description, if any."""
        problems = []
        if self._feeder is not None:
            self._feeder.cancel()
            try:
                await self._feeder
            except asyncio.CancelledError:
                pass
        if self.is_open:
            try:
                await self.lease.stop_arm(self.arm)
            except Exception as error:  # report, don't mask the caller's own error
                problems.append(f"stop_arm failed: {type(error).__name__}: {error}")
        if self._error is not None:
            problems.append(f"keep-alive failed: {type(self._error).__name__}: {self._error}")
        return "; ".join(problems) or None
