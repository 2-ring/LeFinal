"""The start state of a sub-goal: arm joints, gripper, where the named objects are, and reach warnings.

An object on the table is flagged when it lies outside the reach band (distance from the base) or when
the gripper cannot point straight down over it at comfortable_hover_m above its top (URDF estimate,
robot.sensing.reach); the cycle prints the warnings and the proposer sees them in later cycles.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from autotune.loop.config import LoopConfig
from autotune.loop.scene import ObjectFix
from autotune.robot.sensing.reach import max_down_height
from autotune.robot.recording.runlog import RunLog


@dataclass
class Snapshot:
    t_ns: int
    joints: list[float]                 # measured arm joints, RUA radians
    gripper: float                      # measured opening, 0 closed .. 1 open
    objects: dict[str, dict] = field(default_factory=dict)   # name -> ObjectFix.to_dict()
    stand_image: str | None = None      # file in the run folder
    reach: dict[str, dict] = field(default_factory=dict)     # name -> distance, band, straight-down hover room
    warnings: list[str] = field(default_factory=list)        # reach problems, in words

    def positions(self) -> dict[str, tuple | None]:
        return {n: (tuple(o["xyz"]) if o.get("visible") and o.get("xyz") else None) for n, o in self.objects.items()}

    def to_dict(self) -> dict:
        return asdict(self)


def reach_notes(fixes: dict[str, ObjectFix], cfg: LoopConfig) -> tuple[dict[str, dict], list[str]]:
    """Per located table object: distance from the base, whether it is in the reach band, and the highest
    straight-down hover above its top; plus a warning for each object outside the comfortable band."""
    reach, warnings = {}, []
    for name, fix in fixes.items():
        if not fix.visible or fix.xyz is None or fix.pixel is None:  # not located, or held at the gripper
            continue
        distance = float(np.hypot(fix.xyz[0], fix.xyz[1]))
        top = max_down_height(distance)
        room = None if top is None else top - float(fix.xyz[2])
        in_band = cfg.reach_min_m <= distance <= cfg.reach_max_m
        reach[name] = {"distance_m": round(distance, 3), "in_band": in_band,
                       "straight_down_hover_m": None if room is None else round(room, 3)}
        where = f"the {name} is {distance * 100:.0f} cm from the robot base"
        if not in_band:
            warnings.append(f"{where}, outside the reach band ({cfg.reach_min_m * 100:.0f}-"
                            f"{cfg.reach_max_m * 100:.0f} cm); it may need a tilted approach, a push closer, or a human")
        elif room is None or room <= 0:
            warnings.append(f"{where}: the gripper cannot point straight down over it; approach it tilted")
        elif room < cfg.comfortable_hover_m:
            warnings.append(f"{where}: pointing straight down, the gripper reaches at most {room * 100:.0f} cm "
                            f"above it; hover lower or approach tilted, over it rather than elsewhere")
    return reach, warnings


def take(observation, fixes: dict[str, ObjectFix], log: RunLog, label: str, cfg: LoopConfig | None = None) -> Snapshot:
    """Build and persist a snapshot (snapshots/<label>.json + the stand image it was located in)."""
    folder = log.dir / "snapshots"
    folder.mkdir(exist_ok=True)
    image = f"snapshots/{label}-stand.jpg"
    cv2.imwrite(str(log.dir / image), observation.images["stand"])
    snap = Snapshot(observation.t_ns, [float(j) for j in observation.joints], float(observation.gripper),
                    {n: f.to_dict() for n, f in fixes.items()}, image)
    if cfg is not None:
        snap.reach, snap.warnings = reach_notes(fixes, cfg)
    (folder / f"{label}.json").write_text(json.dumps(snap.to_dict(), indent=2))
    return snap
