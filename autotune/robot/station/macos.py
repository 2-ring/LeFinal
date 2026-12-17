"""Prepare the Mac RUA profile using the same local devices as LeRobot."""
import json
import re
import sys
import tomllib
from pathlib import Path


def prepare(profile: str, follower_id: str, port: str, camera_ids: dict) -> tuple[str, str, str]:
    feetech = tomllib.loads(profile)["feetech"]
    if follower_id != feetech["calibration_ids"]["arm"]:
        raise ValueError("FOLLOWER_ID does not match the RUA calibration ID")
    if not re.fullmatch(r"/dev/(?:tty|cu)\.[\w.-]+", port):
        raise ValueError("Check FOLLOWER_PORT in config.env")
    port = port.replace("/dev/tty.", "/dev/cu.")
    # Only change the serial device. Preserve the profile's calibration and offsets.
    original = json.dumps(feetech["ports"]["arm"])
    profile = profile.replace(original, json.dumps(port), 1)
    if tomllib.loads(profile)["feetech"]["ports"]["arm"] != port:
        raise ValueError("Could not set the Mac serial port in the RUA profile")
    # RUA accepts AVFoundation unique IDs directly. Numeric indices can swap
    # even between two camera opens within the same process.
    if not isinstance(camera_ids, dict):
        raise ValueError("MACOS_CAMERA_IDS must be a JSON object")
    stand, wrist = camera_ids.get("stand"), camera_ids.get("wrist")
    if stand == wrist or not all(isinstance(uid, str) and re.fullmatch(r"0x[\da-fA-F]+", uid)
                                 for uid in (stand, wrist)):
        raise ValueError("Set distinct USB stand and wrist MACOS_CAMERA_IDS in config.env")
    return profile, stand, wrist


if __name__ == "__main__":
    from setup_config import ROOT, read_value  # station.sh adds scripts/ to PYTHONPATH

    try:
        config = (ROOT / "config.env").read_text()
        profile, stand, wrist = prepare(
            Path(sys.argv[1]).read_text(), read_value(config, "FOLLOWER_ID"),
            read_value(config, "FOLLOWER_PORT"), json.loads(read_value(config, "MACOS_CAMERA_IDS") or "{}"))
        Path(sys.argv[2]).write_text(profile)
        print(stand, wrist)
    except (OSError, ValueError) as error:
        sys.exit(f"Mac station configuration: {error}")
