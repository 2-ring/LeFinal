"""Shared cleanup for the direct and hybrid laptop runners."""

import time

from autotune.robot.robot import Robot, Session


async def park_after_session(robot: Robot, session: Session | None, *, slow: bool = False) -> bool:
    """Never move through an unconfirmed release or mask the original run error."""
    disabled = False
    if session is not None and session.outcome.get("withdrawal_pending"):
        print("Automatic parking withheld. Clearance after release is unconfirmed.")
    else:
        try:
            disabled = await robot.park(slow=slow)
        except Exception as error:
            print(f"Parking error: {type(error).__name__}: {error}")
    if disabled:
        print("Arm disabled.", flush=True)
    else:
        print("Parking failed. Check the arm now. Torque may still be on.", flush=True)
    if session is not None:
        try:
            session.log.write("parking.json", {"disabled": disabled, "checked_ns": time.time_ns()})
        except Exception as error:
            print(f"Could not save parking record: {error}")
    return disabled
