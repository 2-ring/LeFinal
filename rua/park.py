"""Rehome the arm through RUA, then disable torque -- only if it actually reached rest.

Releasing torque away from the rest pose lets the arm fall, so a failed rehome leaves the
arm holding and exits non-zero. A rehome whose only shortfall is the gripper (e.g. it is
holding something) still counts as reaching rest.
Usage: .venv/bin/python rua/park.py
"""
import asyncio
import sys

from hebbian_rua import StationClient


async def park() -> int:
    async with StationClient() as station:
        arm = station.arm(await station.resolve_arm_name(None))
        if (await arm.state()).mode == "disabled":
            print("already disabled")
            return 0
        async with station.holding_lease("park") as lease:
            result = await lease.arm(arm.name).rehome()
        detail = result.detail or ""
        print("rehome:", result.outcome, detail[:160])
        if not (result.completed or "gripper" in detail.lower()):
            print("NOT disabling: the arm did not reach rest and is still holding. Check it first.")
            return 1
        print("disable:", (await arm.disable()).outcome)
        return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(park()))
