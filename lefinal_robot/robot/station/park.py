"""Park the arm: rehome through RUA, then release torque only if it reached rest.

Usage: .venv/bin/python -m lefinal_robot.robot.station.park   (exit 1 if the arm was left holding)
"""
import asyncio
import sys

from lefinal_robot.robot.robot import Robot


async def park() -> int:
    async with Robot.connect(cameras=()) as robot:
        return 0 if await robot.park() else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(park()))
