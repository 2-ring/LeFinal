"""Score independent fixed-jaw observations. Validation never updates the fitted parameters."""
from __future__ import annotations

from collections import Counter, deque
import json
from pathlib import Path

import cv2
import numpy as np

from autotune.robot.sensing.camera_model import CameraModel
from autotune.robot.sensing.kinematics import fk
from autotune.robot.sensing.stand_calibration import red_blobs
from autotune.robot.sensing.stand_fit import marker_xyz

LIMITS_CM = dict(median=1., p90=2., maximum=3., bias=.5)
SECTORS = [f"{side} {dist}" for side in ("left", "center", "right") for dist in ("near", "far")]
LEVELS = ["low", "mid", "high"]
MIN_SAMPLES = 18
GREEN, GOLD, RED = (108, 225, 109), (45, 195, 255), (79, 86, 255)
WHITE, DARK = (243, 244, 241), (38, 29, 23)


def regions(p):
    x, y, z = p
    side = "left" if y < -.08 else "right" if y > .08 else "center"
    dist = "near" if np.hypot(x, y) < .29 else "far"
    return f"{side} {dist}", "low" if z < .09 else "high" if z >= .16 else "mid"


def score(samples):
    counts = Counter(key for s in samples for key in regions(s["tool_m"]))
    # Minimum spatial coverage and orientation diversity are proxies, not a complete reach map.
    missing = [k for k in SECTORS + LEVELS if counts[k] < 2]
    if not samples or np.ptp([s["tilt_deg"] for s in samples]) < 20:
        missing.append("tilt range")
    result = dict(count=len(samples), coverage=dict(counts), missing=missing, limits_cm=LIMITS_CM,
                  minimum=MIN_SAMPLES, passed=False)
    if samples:
        delta = np.array([s["delta_cm"] for s in samples])
        lengths = np.linalg.norm(delta, axis=1)
        bias = delta.mean(axis=0)
        metrics = dict(median=float(np.median(lengths)), p90=float(np.percentile(lengths, 90)),
                       maximum=float(lengths.max()), bias=float(np.linalg.norm(bias)))
        failed = [k for k, v in metrics.items() if not v < LIMITS_CM[k]]
        result.update(metrics_cm=metrics, mean_xy_cm=bias.tolist(), failed=failed,
                      passed=len(samples) >= MIN_SAMPLES and not missing and not failed)
    return result


def text(img, msg, x, y, color=WHITE, size=.56):
    cv2.putText(img, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def error_color(cm):
    return GREEN if cm < 1 else GOLD if cm < 2 else RED


def error_map(samples, report):
    im = np.full((690, 980, 3), DARK, np.uint8)
    text(im, "Stand camera   /   Independent pose checks", 32, 44, size=.85)
    text(im, "Measured tool position (cm)    |    Arrow shows XY error at 3x scale", 32, 80)
    for i in range(-50, 51, 10):
        x = 350 + i*6
        cv2.line(im, (x, 140), (x, 440), (81, 70, 61))
        text(im, str(i), x-10, 465, size=.45)
    for i in range(0, 51, 10):
        y = 140+i*6
        cv2.line(im, (50, y), (650, y), (81, 70, 61))
        text(im, str(i), 16, y+5, size=.45)
    text(im, "BASE", 326, 126)
    text(im, "Lateral Y", 307, 495)
    text(im, "Forward X", 51, 126)
    for s in samples:
        x, y, _ = s["tool_m"]
        start = np.rint([350+600*y, 140+600*x]).astype(int)
        end = np.rint(start + 18*np.array(s["delta_cm"])[::-1]).astype(int)
        color = error_color(s["error_cm"])
        cv2.arrowedLine(im, start, end, color, 2, cv2.LINE_AA, tipLength=.24)
        cv2.circle(im, start, 5, color, -1, cv2.LINE_AA)
    text(im, f"{len(samples)} distinct poses", 689, 135, size=.68)
    for i, (k, limit) in enumerate(LIMITS_CM.items()):
        val = report.get("metrics_cm", {}).get(k)
        if val is not None:
            text(im, f"{k:8} {val:.2f} cm   /   < {limit:g}", 690, 184+i*36, GREEN if val < limit else RED)
    for i, label in enumerate(["< 1 cm", "1 to < 2 cm", "2 cm or more"]):
        text(im, label, 690, 367+i*32, (GREEN, GOLD, RED)[i])
    for i, keys in enumerate([SECTORS[:3], SECTORS[3:], LEVELS]):
        for j, key in enumerate(keys):
            n = report["coverage"].get(key, 0)
            text(im, f"{key}   {n}", 49+218*j, 545+i*34, GREEN if n >= 2 else GOLD)
    text(im, "PASS" if report["passed"] else "REVIEW", 692, 560, GREEN if report["passed"] else GOLD, .9)
    text(im, "Tilt span under 20 deg" if "tilt range" in report["missing"] else "Tilt range covered", 692, 608)
    return im


class Validator:
    def __init__(self, folder: Path):
        self.model = CameraModel.load(folder / "candidate.json")
        self.offset = np.array(json.loads((folder / "report.json").read_text())["marker_offset_m"])
        if self.offset.shape != (3,) or not np.isfinite(self.offset).all():
            raise ValueError("Invalid fixed-jaw offset")
        self.samples = []
        self.history = deque()
        self.last_time = 0
        self.status = "Waiting for marker"
        self.invalid = 0

    def measure(self, frame, joints, t_ns, state_ns):
        if frame.shape[:2] != (self.model.height, self.model.width):
            raise ValueError("Stand frame resolution does not match calibration")
        # Exclude peripheral background. Never pick a blob by proximity to the prediction.
        found = [(u, v) for u, v, area in red_blobs(frame)
                 if 65 <= area <= 1800 and 80 < u < frame.shape[1]-80]
        pose = fk(joints)
        world = marker_xyz(pose, self.offset)
        pred = self.model.project([world])[0]
        cv2.drawMarker(frame, np.rint(pred).astype(int), (255, 216, 52), cv2.MARKER_CROSS, 30, 3)
        if t_ns <= self.last_time:
            self.status = "Waiting for fresh frame"
            return
        if t_ns-self.last_time > 200_000_000:
            self.history.clear()
        self.last_time = t_ns
        if len(found) != 1 or abs(t_ns-state_ns) > 120_000_000:
            self.status = ("Timing mismatch" if len(found) == 1 else
                           "Multiple red spots" if found else "Marker hidden")
            self.history.clear()
            return
        uv = np.array(found[0])
        center = np.rint(uv).astype(int)
        cv2.circle(frame, center, 13, (185, 66, 248), 2, cv2.LINE_AA)
        try:
            observed = self.model.pixel_to_plane(*uv, world[2])
            delta = (observed[:2]-world[:2])*100
            if not np.isfinite(delta).all():
                raise ValueError("Non-finite projection")
        except ValueError:
            self.invalid += 1
            self.history.clear()
            self.status = "Invalid projection"
            return
        cm = float(np.linalg.norm(delta))
        cv2.line(frame, center, np.rint(pred).astype(int), error_color(cm), 2)
        text(frame, f"{cm:.2f} cm", max(10, center[0]-35), max(90, center[1]-23), DARK, .63)
        self.history.append((t_ns, state_ns, joints, uv))
        while self.history[0][0] < t_ns-600_000_000:
            self.history.popleft()
        times, states, q, positions = zip(*self.history)
        if (t_ns-times[0] < 420_000_000 or max(states)-min(states) < 350_000_000
                or len(set(states)) < 4 or np.max(np.ptp(q, axis=0)) > .015
                or np.max(np.ptp(positions, axis=0)) > 5):
            self.status = "Hold still for 0.6 s"
            return
        if any(np.linalg.norm(pose[:3, 3]-s["tool_m"]) < .025 and
               np.max(np.abs(joints-s["joints"])) < .22 for s in self.samples):
            self.status = "Already sampled   /   Move to a new pose"
            return
        self.samples.append(dict(t_ns=t_ns, state_ns=state_ns, joints=joints.tolist(), tool_m=pose[:3, 3].tolist(),
                                 tilt_deg=float(np.degrees(np.arccos(np.clip(-pose[2, 2], -1, 1)))),
                                 marker_m=world.tolist(), predicted_px=pred.tolist(), observed_px=uv.tolist(),
                                 delta_cm=delta.tolist(), error_cm=cm))
        self.status = f"Saved   {cm:.2f} cm"
        return self.samples[-1]

    def overlay(self, frame, mode, controls):
        result = score(self.samples)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 69), DARK, -1)
        text(frame, mode, 16, 26, GOLD, .64)
        text(frame, self.status, 425, 26)
        text(frame, f"{len(self.samples)} poses   /   goal {MIN_SAMPLES}+", 995, 26)
        text(frame, "+ predicted", 16, 55, (255, 216, 52))
        text(frame, "O observed", 170, 55, (185, 95, 255))
        metrics = result.get("metrics_cm", {})
        text(frame, "     ".join(f"{k}  {v:.2f} cm" for k, v in metrics.items()), 425, 55)
        cv2.rectangle(frame, (0, frame.shape[0]-70), (frame.shape[1], frame.shape[0]), DARK, -1)
        if result["missing"]:
            hint = "Still needed    " + ", ".join(result["missing"])
        elif len(self.samples) < MIN_SAMPLES:
            hint = f"Regions covered    /    {MIN_SAMPLES-len(self.samples)} more distinct poses"
        else:
            hint = "Regions covered    /    You can finish now"
        text(frame, hint, 16, frame.shape[0]-43)
        text(frame, controls, 16, frame.shape[0]-14, GOLD)
        return frame

    def finish(self, folder, source, completed):
        result = score(self.samples)
        result.update(source=source, completed=completed, invalid_projections=self.invalid)
        result["passed"] &= completed and self.invalid == 0
        (folder / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        if not cv2.imwrite(str(folder / "workspace.png"), error_map(self.samples, result)):
            raise OSError("Failed to save workspace map")
        print(folder, json.dumps(result), flush=True)
        return result
