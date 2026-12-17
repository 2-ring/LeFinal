"""Fit a staged stand-camera candidate from reviewed sweeps of the same lens and fixed jaw."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from autotune.robot.sensing.camera_model import CameraModel
from autotune.robot.sensing.kinematics import fk


def marker_xyz(poses, offset):
    """The tape is offset from the tool origin and rotates with the fixed jaw."""
    return poses[..., :3, 3] + poses[..., :3, :3] @ offset


def read_sweep(folder: Path):
    with (folder / "points.csv").open() as f:
        rows = list(csv.DictReader(f))
    poses = np.array([fk([float(row[f"j{i}"]) for i in range(5)]) for row in rows])
    pixels = np.array([[float(row["u"]), float(row["v"])] for row in rows])
    if (len(rows) < 15 or not np.isfinite(poses).all() or not np.isfinite(pixels).all()
            or np.any(np.ptp(pixels, axis=0) < [180, 100])
            or np.any(pixels < 0) or np.any(pixels >= [1280, 720])):
        raise ValueError(f"Insufficient or invalid marker coverage in {folder}")
    return poses, pixels


def solve(sweeps, initial):
    # Same intrinsics and fixed-jaw offset across sweeps, independent extrinsics.
    # OpenCV's rational radial factor is (1 + k1*r^2) / (1 + k4*r^2).
    def unpack(params):
        f, k1, ratio = params[:3]
        k4 = k1 * ratio
        K = np.array([[f, 0., 640.], [0., f, 360.], [0., 0., 1.]])
        dist = np.array([k1, 0., 0., 0., 0., k4, 0., 0.])
        return [CameraModel(K, dist, v[:3], v[3:], 1280, 720)
                for v in params[6:].reshape(-1, 6)], params[3:6]

    def residual(params):
        models, offset = unpack(params)
        return np.concatenate([(m.project(marker_xyz(poses, offset)) - uv).ravel()
                               for m, (poses, uv) in zip(models, sweeps, strict=True)])

    # Parameterize k4/k1 below 9 so every refit has monotone radial projection.
    lo, hi = np.full_like(initial, -np.inf), np.full_like(initial, np.inf)
    lo[:3], hi[:3] = [1., .001, 0.], [np.inf, np.inf, 8.99]
    result = least_squares(residual, initial, bounds=(lo, hi), max_nfev=300)
    if not result.success:
        raise ValueError(result.message)
    models, offset = unpack(result.x)
    model = models[0]
    if np.linalg.norm(offset) > .08:
        raise ValueError("Unstable camera fit. Check the marker detections and sweep coverage.")
    return model, offset


def roundtrip(model):
    errors = []
    for u in np.linspace(0, model.width-1, 17):
        for v in np.linspace(0, model.height-1, 11):
            origin, direction = model.ray(u, v)
            errors.append(np.linalg.norm(model.project([origin + direction])[0] - [u, v]))
    return float(np.max(errors))


def fit(current: Path, reference: Path, out: Path):
    if current.resolve() == reference.resolve():
        raise ValueError("Use two distinct reviewed sweeps")
    sweeps = [read_sweep(p) for p in (current, reference)]
    seeds = [CameraModel.load(p / "candidate.json") for p in (current, reference)]
    if any((m.width, m.height) != (1280, 720) for m in seeds):
        raise ValueError("Both sweeps must use the 1280x720 stand feed")
    initial = np.concatenate([[450., .4, 2., .0094, .0017, -.0269],
                              *[np.r_[m.rvec, m.tvec] for m in seeds]])
    model, offset = solve(sweeps, initial)
    poses, pixels = sweeps[0]
    residual = model.project(marker_xyz(poses, offset)) - pixels
    model.rms_pixels = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    errors = []
    for i, uv in enumerate(pixels):
        train = np.arange(len(poses)) != i
        m, o = solve([(poses[train], pixels[train]), sweeps[1]], initial)
        p = marker_xyz(poses[i], o)
        errors.append(float(np.linalg.norm(m.pixel_to_plane(*uv, p[2]) - p)))
    model.holdout_error_m = float(np.median(errors))
    worst = roundtrip(model)
    if not np.isfinite(errors).all() or not np.isfinite(worst) or worst > 1:
        raise ValueError("Invalid projection or excessive lens round-trip error")
    report = dict(current=str(current), reference=str(reference), marker_offset_m=offset.tolist(),
                  samples=[len(s[0]) for s in sweeps], rms_pixels=model.rms_pixels,
                  roundtrip_max_px=worst, holdout_cm=dict(zip(("median", "p90", "max"),
                  np.percentile(errors, [50, 90, 100])*100)), holdout_errors_m=errors)
    out.mkdir(parents=True, exist_ok=False)
    model.save(out / "candidate.json")
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(out, report["holdout_cm"], "max round-trip px", round(worst, 3))
