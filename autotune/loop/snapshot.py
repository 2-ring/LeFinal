"""The start state of a sub-goal: arm joints, gripper, and where the named objects are."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import cv2

from autotune.loop.scene import ObjectFix
from autotune.robot.recording.runlog import RunLog


@dataclass
class Snapshot:
    t_ns: int
    joints: list[float]                 # measured arm joints, RUA radians
    gripper: float                      # measured opening, 0 closed .. 1 open
    objects: dict[str, dict] = field(default_factory=dict)   # name -> ObjectFix.to_dict()
    stand_image: str | None = None      # file in the run folder

    def positions(self) -> dict[str, tuple | None]:
        return {n: (tuple(o["xyz"]) if o.get("visible") and o.get("xyz") else None) for n, o in self.objects.items()}

    def to_dict(self) -> dict:
        return asdict(self)


def take(observation, fixes: dict[str, ObjectFix], log: RunLog, label: str) -> Snapshot:
    """Build and persist a snapshot (snapshots/<label>.json + the stand image it was located in)."""
    folder = log.dir / "snapshots"
    folder.mkdir(exist_ok=True)
    image = f"snapshots/{label}-stand.jpg"
    cv2.imwrite(str(log.dir / image), observation.images["stand"])
    snap = Snapshot(observation.t_ns, [float(j) for j in observation.joints], float(observation.gripper),
                    {n: f.to_dict() for n, f in fixes.items()}, image)
    (folder / f"{label}.json").write_text(json.dumps(snap.to_dict(), indent=2))
    return snap
