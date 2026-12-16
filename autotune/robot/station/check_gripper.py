"""Test an empty gripper via RUA with the arm resting securely and the workspace clear."""
import argparse
import asyncio
import math

from autotune.robot.robot import Robot, RobotNotReady, mode


async def check_gripper(robot: Robot) -> None:
    arm = robot.station.arm(robot.arm)
    robot.require_ready(await robot.check())
    if mode(await arm.state()) != "disabled" or (await robot.station.state()).lease:
        raise RobotNotReady("Start with the arm disabled and the station unleased.")
    if robot.units.gripper_steps(0) < robot.units.gripper_range[0] + 1:
        raise RobotNotReady("The full-close target must be at least one tick above motor 6's minimum.")

    await robot.enable()
    try:
        async with robot.station.holding_lease("Empty gripper check") as lease:
            # The first partial opening checks the live station's angle mapping before closing.
            for opening in (0.4, 0.0, 0.4):
                result = await lease.arm(robot.arm).set_gripper(opening)
                if not result.completed:
                    raise RobotNotReady(f"Gripper command failed: {result.detail or result.outcome}")
                angle = result.record.command.target_angle_radians
                if not math.isclose(angle, robot.units.travel.angle(opening), abs_tol=1e-8):
                    raise RobotNotReady("Station gripper angles differ from the profile. Restart RUA.")
                grip = result.record.phase.completion.gripper
                if grip is None or grip.kind != "reached":
                    raise RobotNotReady(f"Empty gripper stopped short: {result.detail}")
                state = await arm.state()
                if state.fault or state.active_trip:
                    raise RobotNotReady(str(state.fault or state.active_trip))
                print(f"Reached {opening:.0%} opening (target {angle:.6f} rad)", flush=True)
    finally:
        # Only the gripper was commanded. Do not rehome or retry a failed close.
        result = await arm.disable()
        if not result.completed or mode(await arm.state()) != "disabled":
            raise RobotNotReady("Could not verify torque off. Check the station.")
    print("Gripper check passed. Arm disabled.")


async def main() -> None:
    async with Robot.connect() as robot:
        await check_gripper(robot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empty", required=True, action="store_true",
                        help="Enable the supported arm, cycle the empty jaws, then disable the arm.")
    parser.parse_args()
    try:
        asyncio.run(main())
    except (ConnectionError, RobotNotReady) as error:
        raise SystemExit(str(error)) from error
