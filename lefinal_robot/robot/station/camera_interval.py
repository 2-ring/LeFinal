"""Set a V4L2 camera's frame interval (VIDIOC_S_PARM). No dependencies.

The wrist camera (32e6:9005, YUYV-only) reports an interval of 0/1, which RUA's camera
backend rejects as a 1/0 frame rate. Setting a real interval persists until the device
is re-plugged. Usage: python3 lefinal_robot/robot/station/camera_interval.py DEVICE [FPS]   (no FPS: just print)
"""
import fcntl
import os
import struct
import sys

G_PARM, S_PARM, CAPTURE = 0xC0CC5615, 0xC0CC5616, 1


def interval(fd: int) -> tuple[int, int]:
    buf = bytearray(struct.pack("I", CAPTURE) + bytes(200))
    fcntl.ioctl(fd, G_PARM, buf)
    _, _, num, den = struct.unpack_from("IIII", buf, 4)
    return num, den


def set_fps(device: str, fps: int) -> tuple[int, int]:
    fd = os.open(device, os.O_RDWR)
    try:
        buf = bytearray(struct.pack("I", CAPTURE) + bytes(200))
        struct.pack_into("IIII", buf, 4, 0, 0, 1, fps)
        fcntl.ioctl(fd, S_PARM, buf)
        return interval(fd)
    finally:
        os.close(fd)


if __name__ == "__main__":
    device = sys.argv[1]
    if len(sys.argv) > 2:
        print("interval %d/%d" % set_fps(device, int(sys.argv[2])))
    else:
        fd = os.open(device, os.O_RDONLY)
        print("interval %d/%d" % interval(fd))
        os.close(fd)
