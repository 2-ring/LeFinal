"""Resolve saved macOS camera identities to the indices LeRobot opens."""

import json
import subprocess
import sys
import time


def macos_camera_ids():
    # Match OpenCV's AVFoundation backend: video and muxed devices sorted by uniqueID.
    script = """
        ObjC.import("AVFoundation")
        const camera = $.NSClassFromString("AVCaptureDevice")
        const devices = camera.devicesWithMediaType($.AVMediaTypeVideo)
            .arrayByAddingObjectsFromArray(camera.devicesWithMediaType($.AVMediaTypeMuxed))
        const ids = ObjC.unwrap(devices).map(device => device.uniqueID)
        ids.sort((left, right) => left.compare(right))
        JSON.stringify(ids.map(id => ObjC.unwrap(id)))
    """
    result = subprocess.run(["/usr/bin/osascript", "-l", "JavaScript", "-e", script],
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Could not list macOS cameras: {result.stderr.strip()}")
    return json.loads(result.stdout)


def resolve_cameras(cameras, saved_ids):
    if not isinstance(cameras, dict) or not isinstance(saved_ids, dict):
        raise ValueError("Camera settings and saved camera IDs must be JSON objects.")
    if sys.platform != "darwin" or not saved_ids or not cameras:
        return cameras
    required = {name: uid for name, uid in saved_ids.items() if name in cameras}
    deadline = time.monotonic() + 8
    while True:
        devices = macos_camera_ids()
        missing = [name for name, uid in required.items() if uid not in devices]
        if not missing:
            break
        if time.monotonic() >= deadline:
            raise ValueError(f"Missing saved camera(s): {', '.join(missing)}. macOS reported IDs: {devices}. "
                             "Reconnect the cameras to their saved USB ports, or run "
                             "python scripts/setup_config.py --cameras-only to reassign them.")
        time.sleep(0.5)
    for name, uid in required.items():
        cameras[name]["index_or_path"] = devices.index(uid)
    return cameras


if __name__ == "__main__":
    try:
        cameras = resolve_cameras(json.loads(sys.argv[1]), json.loads(sys.argv[2] or "{}"))
        print(json.dumps(cameras, separators=(",", ":")))
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
