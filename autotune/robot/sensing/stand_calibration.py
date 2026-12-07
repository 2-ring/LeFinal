"""Calibrate the fixed stand camera to the robot frame, and check the result.

  collect   MOVES THE ARM over a grid above the table. A strip of red tape on the tip of the
            gripper's fixed jaw is detected in each stand image; the measured joints give the
            gripper pose (via FK). Saves data/autotune/calibration/runs/<time>/points.csv + images.
  fit       Fits intrinsics, k1 distortion and camera pose jointly with the marker's offset
            on the gripper (Nelder-Mead over the offset, OpenCV calibrateCamera inside), drops
            reprojection outliers, reports leave-one-out error, writes the calibration.
  check     Draws the robot-frame table grid, the reach band and the gripper on the live
            stand image (data/autotune/calibration/check.jpg). No motion.

Usage: .venv/bin/python -m autotune.robot.sensing.stand_calibration collect|fit [RUN]|check
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import time
from datetime import datetime
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

from autotune.robot.sensing.camera_model import CameraModel
from autotune.robot.sensing.kinematics import fk
from autotune.paths import CALIBRATION_RUNS, STAND_CALIBRATION

RUNS = CALIBRATION_RUNS / "runs"
GRID = dict(x=(0.18, 0.24, 0.30, 0.36, 0.42), y=(-0.15, -0.05, 0.05, 0.15), z=(0.07, 0.16))
MIN_BLOB_AREA = 100  # smaller red blobs are scenery or a hidden marker
REACH_BAND_M = (0.18, 0.38)
FLAGS = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST
         | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_PRINCIPAL_POINT)


def red_blobs(bgr: np.ndarray) -> list[tuple[float, float, float]]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 120, 70), (8, 255, 255)) | cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    blobs = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(contour)
        if area >= 15:
            m = cv2.moments(contour)
            blobs.append((m["m10"] / m["m00"], m["m01"] / m["m00"], area))
    return blobs


def marker(bgr: np.ndarray, static: list[tuple[float, float]]) -> tuple[float, float, float] | None:
    """Largest red blob that is not at a known static spot."""
    moving = [b for b in red_blobs(bgr) if all(np.hypot(b[0] - u, b[1] - v) > 40 for u, v in static)]
    return max(moving, key=lambda b: b[2]) if moving else None


async def _stand_image(station) -> np.ndarray:
    data = await station.camera_jpeg("stand")
    jpeg = data if isinstance(data, (bytes, bytearray)) else data.jpeg
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


async def collect() -> Path:
    from hebbian_rua import StationClient
    from autotune.robot.robot import mode
    from hebbian_rua.client.contract.station_api import PreviewRefused, ProjectedPoseOutcome, QuaternionOrientation
    from hebbian_rua.client.station_client import WorldPositionMeters

    out = RUNS / f"{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    rows = []
    async with StationClient() as station:
        arm = station.arm(await station.resolve_arm_name(None))
        if mode(await arm.state()) != "holding":
            print("enable:", (await arm.enable()).outcome)
        async with station.holding_lease("stand camera calibration") as lease:
            mover = lease.arm(arm.name)

            async def go(target) -> object | None:
                preview = await arm.preview_pose(WorldPositionMeters(list(target)))
                if isinstance(preview, PreviewRefused) or not (
                        isinstance(preview.outcome, ProjectedPoseOutcome) and preview.outcome.within_tolerance):
                    return None
                return await mover.move_to_pose(WorldPositionMeters(list(target)),
                                                QuaternionOrientation(quaternion=preview.outcome.pose.quaternion),
                                                max_joint_speed=0.6)

            # Red spots visible both at rest and with the arm raised are scenery, not the marker.
            at_rest = red_blobs(await _stand_image(station))
            await go((0.30, 0.0, 0.20))
            time.sleep(0.6)
            raised = red_blobs(await _stand_image(station))
            static = [(u, v) for u, v, _ in at_rest if any(np.hypot(u - a, v - b) < 15 for a, b, _ in raised)]
            print("ignoring static red spots:", [(round(u), round(v)) for u, v in static])
            for index, (x, z, y) in enumerate(product(GRID["x"], GRID["z"], GRID["y"])):
                result = await go((x, y, z))
                # stopped_short still has an exact measured pose, which is all the fit needs
                if result is None or not (result.completed or result.outcome == "stopped_short"):
                    print(f"skip {x:.2f},{y:.2f},{z:.2f}: {'unreachable' if result is None else result.outcome}")
                    continue
                time.sleep(0.6)
                joints = list((await arm.state()).measured_joints)
                image = await _stand_image(station)
                found = marker(image, static)
                cv2.imwrite(str(out / f"{index:02d}.jpg"), image)
                print(f"{x:.2f},{y:.2f},{z:.2f} -> marker {None if not found else (round(found[0]), round(found[1]))}")
                if found:
                    rows.append([*joints, *found, f"{index:02d}.jpg"])
            print("rehome:", (await mover.rehome()).outcome)
    with (out / "points.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["j0", "j1", "j2", "j3", "j4", "u", "v", "area", "image"], *rows])
    print(f"{len(rows)} marker detections saved to {out}")
    return out


def drop_static_detections(rows: list[dict], radius_px: float = 30.0, min_repeats: int = 3) -> list[dict]:
    """Drop detections that sit at the same pixel across several different arm poses: that is scenery
    (or a person's hand) that happens to look red, not the marker, which moves with the gripper."""
    uv = np.array([[float(r["u"]), float(r["v"])] for r in rows])
    keep = []
    for i, r in enumerate(rows):
        near = np.sum(np.linalg.norm(uv - uv[i], axis=1) < radius_px) - 1
        if near < min_repeats:
            keep.append(r)
    if len(keep) < len(rows):
        print(f"dropped {len(rows) - len(keep)} detections that stayed put across poses (not the marker)")
    return keep


def fit(run: Path | None = None) -> dict:
    run = run or max(RUNS.glob("*"))
    rows = [r for r in csv.DictReader(open(run / "points.csv")) if float(r["area"]) >= MIN_BLOB_AREA]
    rows = drop_static_detections(rows)
    poses = np.array([fk([float(r[f"j{i}"]) for i in range(5)]) for r in rows])
    pixels = np.array([[float(r["u"]), float(r["v"])] for r in rows], np.float32)
    width, height = 1280, 720

    def marker_world(offset, idx):
        return (poses[idx, :3, :3] @ offset + poses[idx, :3, 3]).astype(np.float32)

    def camera(offset, idx) -> CameraModel:
        k0 = np.array([[700, 0, width / 2], [0, 700, height / 2], [0, 0, 1]], float)
        rms, k, dist, rvecs, tvecs = cv2.calibrateCamera([marker_world(offset, idx)], [pixels[idx]], (width, height),
                                                         k0, np.zeros(5), flags=FLAGS)
        return CameraModel(k, dist.reshape(-1), rvecs[0].reshape(3), tvecs[0].reshape(3), width, height, rms)

    def solve(idx):
        best = minimize(lambda o: camera(o, idx).rms_pixels, np.zeros(3), method="Nelder-Mead",
                        options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 400})
        return best.x, camera(best.x, idx)

    idx = np.arange(len(rows))
    offset, model = solve(idx)
    error = np.linalg.norm(model.project(marker_world(offset, idx)) - pixels, axis=1)
    keep = idx[error < max(3 * np.median(error), 6)]
    if len(keep) < len(idx):
        offset, model = solve(keep)
    loo = []
    for i in keep:
        o, m = solve(keep[keep != i])
        target = marker_world(o, [i])[0]
        try:
            loo.append(np.linalg.norm(m.pixel_to_plane(*pixels[i], target[2])[:2] - target[:2]))
        except ValueError:  # a degenerate held-out fit; count it as a miss rather than abort
            loo.append(np.inf)
    loo = np.array(loo) * 100
    finite = loo[np.isfinite(loo)]
    print(f"held-out fits that failed: {int((~np.isfinite(loo)).sum())} of {len(loo)}")
    loo = finite
    model.holdout_error_m = float(np.median(loo)) / 100
    report = {"run": run.name, "points_used": int(len(keep)), "dropped": int(len(idx) - len(keep)),
              "rms_pixels": round(model.rms_pixels, 2), "marker_offset_cm": np.round(100 * offset, 2).tolist(),
              "holdout_median_cm": round(float(np.median(loo)), 2), "holdout_90pct_cm": round(float(np.percentile(loo, 90)), 2),
              "holdout_max_cm": round(float(loo.max()), 2), "camera_position_m": model.center_world.round(3).tolist()}
    model.save(STAND_CALIBRATION)
    (run / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def draw_check(image: np.ndarray, model: CameraModel, tool_position=None) -> np.ndarray:
    """Robot-frame 10 cm table grid (yellow), axes, reach band (green), gripper (magenta)."""
    def polyline(points, colour, width=2):
        pts = model.project(np.asarray(points)).astype(int)
        cv2.polylines(image, [pts.reshape(-1, 1, 2)], False, colour, width)

    for x in np.arange(0.0, 0.51, 0.1):
        polyline(np.linspace([x, -0.25, 0], [x, 0.25, 0], 40), (0, 255, 255))
    for y in np.arange(-0.2, 0.21, 0.1):
        polyline(np.linspace([0, y, 0], [0.5, y, 0], 40), (0, 255, 255))
    for axis, colour in ((0, (0, 0, 255)), (1, (0, 255, 0)), (2, (255, 0, 0))):
        end = np.zeros(3); end[axis] = 0.1
        polyline(np.linspace(np.zeros(3), end, 10), colour, 4)
    a = np.linspace(-np.pi / 2, np.pi / 2, 80)
    for r in REACH_BAND_M:
        polyline(np.c_[r * np.cos(a), r * np.sin(a), np.zeros_like(a)], (0, 200, 0), 3)
    if tool_position is not None:
        u, v = model.project(np.asarray(tool_position)[None])[0].astype(int)
        cv2.circle(image, (int(u), int(v)), 10, (255, 0, 255), 3)
    return image


async def check() -> Path:
    from hebbian_rua import StationClient
    async with StationClient() as station:
        image = await _stand_image(station)
        tool = (await station.arm(await station.resolve_arm_name(None)).state()).tool.position
    out = CALIBRATION_RUNS / "check.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), draw_check(image, CameraModel.load(), tool))
    print(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["collect", "fit", "check"])
    parser.add_argument("run", nargs="?", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        fit(asyncio.run(collect()))
    elif args.command == "fit":
        fit(args.run)
    else:
        asyncio.run(check())
