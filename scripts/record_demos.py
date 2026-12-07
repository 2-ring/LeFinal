"""Record consecutive general teleoperation episodes in the local diverse_demos dataset."""

import argparse
import fcntl
import json
import time
from contextlib import ExitStack
from functools import partial
from threading import Lock
import tempfile
from pathlib import Path
from unittest.mock import patch

from camera_preview import configured_cameras, open_camera_viewer
from setup_config import ROOT, read_preview_frame, read_value


def connect_recording_camera(name, camera, connect):
    """Allow a USB camera to return empty frames during startup."""
    try:
        connect(warmup=False)
        read_preview_frame(camera)
    except (OSError, RuntimeError) as error:
        if camera.is_connected:
            camera.disconnect()
        raise RuntimeError(f"Could not start the {name} camera ({camera}): {error}") from error


def latest_preview(camera):
    """During reset, show the most recent image even if the next one is late."""
    with camera.frame_lock:
        return camera.latest_frame


def capture_episode(loop, folder, joints, scale, **kwargs):
    from molmo_capture import encode_frame, save_aligned

    robot = kwargs["robot"]
    observe, send = robot.get_observation, robot.send_action
    wrist = robot.cameras["wrist"]
    read_wrist = wrist.read
    stand_frames, wrist_frames = [], []
    obs_times, cmd_times, wrist_times = [], [], []
    states, actions = [], []
    wrist_lock = Lock()
    active = True
    wrist_error = None

    def camera_read(*args, **options):
        nonlocal wrist_error
        rgb = read_wrist(*args, **options)
        stamp = time.monotonic_ns()
        with wrist_lock:
            if active and wrist_error is None:
                try:
                    wrist_frames.append(encode_frame(rgb))
                    wrist_times.append(stamp)
                except Exception as exc:
                    wrist_error = exc
        return rgb

    def get_observation():
        nonlocal observation, receipt
        observation = observe()
        receipt = time.monotonic_ns()
        return observation

    def send_action(action):
        start = time.monotonic_ns()
        sent = send(action)
        stand_frames.append(encode_frame(observation["stand"]))
        obs_times.append(receipt)
        cmd_times.append(start)
        states.append([observation[k] for k in joints])
        actions.append([sent[k] for k in joints])
        if wrist_error:
            raise wrist_error
        return sent

    observation, receipt = {}, 0
    with ExitStack() as stack:
        for camera in robot.cameras.values():
            stack.enter_context(patch.object(camera, "async_read", partial(camera.async_read, timeout_ms=1000)))
        stack.enter_context(patch.object(wrist, "read", camera_read))
        stack.enter_context(patch.object(robot, "get_observation", get_observation))
        stack.enter_context(patch.object(robot, "send_action", send_action))
        try:
            loop(**kwargs)
        finally:
            with wrist_lock:
                active = False
    if wrist_error:
        raise wrist_error
    if not states or kwargs["events"]["rerecord_episode"]:
        return False
    if min(len(states), len(wrist_times)) < 2 or min(obs_times[-1], wrist_times[-1]) <= max(
            obs_times[0], cmd_times[0], wrist_times[0]):
        print("Demo too short to align both cameras. Try again.", flush=True)
        return False
    save_aligned(folder, stand_frames, wrist_frames, obs_times, cmd_times, wrist_times,
                 states, actions, joints, scale)
    return True


def record_demo(seconds, data_dir, episodes=None):
    import draccus
    from lerobot import record
    from molmo_capture import FPS, episode_folder, episode_indices, joint_scale

    text = (ROOT / "config.env").read_text()
    cameras = configured_cameras(text)
    if not {"stand", "wrist"}.issubset(cameras):
        raise ValueError("Configure the stand and wrist cameras with python scripts/setup_config.py --cameras-only")

    hardware = {}
    calibrations = {}
    for role in ("follower", "leader"):
        arm_id = read_value(text, f"{role.upper()}_ID")
        port = read_value(text, f"{role.upper()}_PORT")
        if not port or port.startswith("REPLACE_WITH_"):
            raise ValueError(f"Set {role.upper()}_PORT in config.env")
        folder = ROOT / "calibration" / role
        calibrations[role] = json.loads((folder / f"{arm_id}.json").read_text())
        hardware[role] = dict(type=f"so101_{role}", port=port, id=arm_id, calibration_dir=str(folder))
    hardware["follower"]["cameras"] = cameras

    data_dir.mkdir(parents=True, exist_ok=True)
    destination = data_dir / "diverse_demos"
    with (data_dir / ".diverse_demos.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another diverse_demos recording is active") from None

        # A failed first connection must not leave an empty dataset to resume.
        with tempfile.TemporaryDirectory(dir=data_dir) as staging:
            robot = record.make_robot_from_config(draccus.decode(record.RobotConfig, hardware["follower"]))
            teleop = record.make_teleoperator_from_config(draccus.decode(record.TeleoperatorConfig, hardware["leader"]))
            joints = list(robot.action_features)
            scale = joint_scale(joints, calibrations["follower"])
            episode = max(episode_indices(destination), default=-1) + 1
            with ExitStack() as session:
                open_camera_viewer("recording", cameras)
                listener, events = record.init_keyboard_listener()
                if listener is not None:
                    session.callback(listener.stop)
                elif episodes != 1:
                    raise RuntimeError("Enable keyboard input for this terminal to start and stop consecutive demos.")
                for arm in (robot, teleop):
                    with ExitStack() as startup:
                        if arm is robot:
                            for name, camera in robot.cameras.items():
                                connect = partial(connect_recording_camera, name, camera, camera.connect)
                                startup.enter_context(patch.object(camera, "connect", connect))
                        arm.connect()
                    session.callback(arm.disconnect)

                options = dict(robot=robot, teleop=teleop, fps=FPS, events=events, display_data=True,
                               single_task="General teleoperation")
                count = 0
                while not events["stop_recording"]:
                    print(f"Recording episode {episode}. Right Arrow to finish, Left Arrow to retry, Esc to end.", flush=True)
                    with tempfile.TemporaryDirectory(dir=staging) as attempt:
                        archive = Path(attempt) / "raw"
                        if capture_episode(record.record_loop, archive, joints, scale, control_time_s=seconds, **options):
                            target = episode_folder(destination, episode)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            archive.rename(target)
                            print(f"Saved episode {episode} in {target}", flush=True)
                            episode += 1
                            count += 1
                    if count == episodes or events["stop_recording"]:
                        break
                    print("Reset the scene. Right Arrow starts recording again. Esc ends the session.", flush=True)
                    events["rerecord_episode"] = False
                    # Only the reset preview may reuse frames. Keep teleoperation responsive
                    # while a camera worker is waiting for its next USB frame.
                    with ExitStack() as previews:
                        for camera in robot.cameras.values():
                            previews.enter_context(patch.object(camera, "async_read", partial(latest_preview, camera)))
                        record.record_loop(control_time_s=float("inf"), **options)
                    events["rerecord_episode"] = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=60, help="maximum episode length (default 60)")
    parser.add_argument("--episodes", type=int, help="stop after this many saved demos (default: until Esc)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="parent folder for the diverse_demos dataset")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("Provide a positive duration.")
    if args.episodes is not None and args.episodes < 1:
        parser.error("Provide a positive episode count.")
    record_demo(args.seconds, args.data_dir.expanduser().resolve(), args.episodes)


if __name__ == "__main__":
    main()
