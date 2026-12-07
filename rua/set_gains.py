"""Write the position gains RUA's preflight expects (P=32 on shoulder_lift and elbow_flex).

RUA verifies but never writes servo gains. LeRobot writes P=16 on every connect, so run
this after using any LeRobot script and before starting the station. Torque stays off;
nothing moves. The station must be stopped (it owns the serial port).
Usage: .venv/bin/python rua/set_gains.py
"""
import tomllib
from pathlib import Path

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

ROOT = Path(__file__).resolve().parents[1]
LOAD_BEARING = ("shoulder_lift", "elbow_flex")
REGISTERS = ("P_Coefficient", "I_Coefficient", "D_Coefficient", "Return_Delay_Time", "Maximum_Acceleration")


def main() -> None:
    feetech = tomllib.loads((ROOT / "rua" / "so101.toml").read_text())["feetech"]
    config = SO101FollowerConfig(port=feetech["ports"]["arm"], id=feetech["calibration_ids"]["arm"],
                                 calibration_dir=ROOT / "calibration" / "follower")
    bus = SO101Follower(config).bus
    bus.connect()
    try:
        for motor in LOAD_BEARING:
            bus.write("P_Coefficient", motor, 32)
        for motor in bus.motors:
            values = [bus.read(r, motor, normalize=False) for r in REGISTERS]
            print(f"{motor:14s} P={values[0]} I={values[1]} D={values[2]} return_delay={values[3]} max_accel={values[4]}")
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
