import asyncio

import numpy as np

from autotune.policies.vla.stream import JointStream


class FakeLease:
    def __init__(self, fail_after=None):
        self.log, self.fail_after = [], fail_after

    async def send(self, arm, command, operation_id):
        await asyncio.sleep(0.002)
        self.log.append(("open", 0, command.joints[0]))
        return object()

    async def update_stream_goal(self, operation, seq, joints, gripper_opening=None):
        await asyncio.sleep(0.004)
        if self.fail_after is not None and len(self.log) >= self.fail_after:
            raise ConnectionError("relay dropped")
        self.log.append(("goal", seq, joints[0]))
        return object()

    async def stop_arm(self, arm):
        self.log.append(("stop", None, None))


def test_goals_never_step_back_and_keep_alive_resends_the_latest():
    async def run():
        lease = FakeLease()
        sent = []
        stream = JointStream(lease, "arm", 1.0, period=1 / 30, on_send=lambda t, j, g: sent.append(j[0]))
        for k in range(20):
            await stream.send(np.array([k, 0, 0, 0, 0.0]), 0.5)
            if k == 10:
                await asyncio.sleep(0.2)  # "inference": only goal 10 may be resent
        assert await stream.close() is None
        return lease.log, sent

    log, sent = asyncio.run(run())
    seqs = [s for kind, s, _ in log if kind == "goal"]
    values = [v for kind, _, v in log if kind in ("open", "goal")]
    assert all(b > a for a, b in zip(seqs, seqs[1:]))
    assert all(b >= a for a, b in zip(values, values[1:]))
    assert values.count(10) > 1 and log[-1][0] == "stop" and sent == values


def test_keep_alive_failure_surfaces():
    async def run():
        stream = JointStream(FakeLease(fail_after=3), "arm", 1.0, period=1 / 30)
        await stream.send(np.zeros(5), 0.5)
        await stream.send(np.ones(5), 0.5)
        await asyncio.sleep(0.2)
        try:
            await stream.send(np.ones(5) * 2, 0.5)
        except ConnectionError:
            return await stream.close()
        raise AssertionError("keep-alive error was not raised")

    assert "keep-alive failed" in asyncio.run(run())
