"""config/loop.toml as typed settings, plus the known-object table."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from autotune.paths import CONFIG_DIR


@dataclass(frozen=True)
class ObjectSpec:
    key: str
    names: tuple[str, ...]
    height_m: float
    footprint_radius_m: float | None = None
    container: bool = False   # moved only by a human during a full reset


@dataclass(frozen=True)
class LoopConfig:
    vla_max_seconds: float
    astra_max_seconds: float
    reset_max_seconds: float
    proposer_effort: str
    above_xy_tolerance_m: float
    above_min_clearance_m: float
    moved_tolerance_m: float
    contact_margin: float
    lift_min_m: float
    object_tolerance_m: float
    joint_tolerance_rad: float
    reach_min_m: float
    reach_max_m: float
    vla_check_seconds: float = 3
    comfortable_hover_m: float = 0.05   # warn when a straight-down hover this far above an object is unreachable
    objects: tuple[ObjectSpec, ...] = field(default_factory=tuple)
    policy: str = "none"                # after a failed VLA attempt: none | arm | full (see config/loop.toml)
    judge_with_geometry: bool = False   # show geometric measurements to the VLM judge (they are always logged)
    max_same_subgoal_failures: int = 2  # consecutive failures of one sub-goal before it may not be proposed again

    def object(self, name: str) -> ObjectSpec | None:
        """The known object a sub-goal's wording refers to ("block" -> purple_block), if any."""
        name = " ".join(name.lower().split())
        for spec in self.objects:
            if name == spec.key.replace("_", " ") or name in spec.names:
                return spec
        return None

    def height(self, name: str) -> float:
        spec = self.object(name)
        return spec.height_m if spec else 0.0


@cache
def load(path: Path = CONFIG_DIR / "loop.toml") -> LoopConfig:
    raw = tomllib.loads(Path(path).read_text())
    objects = tuple(ObjectSpec(key, tuple(v.get("names", [])), float(v["height_m"]), v.get("footprint_radius_m"), bool(v.get("container", False)))
                    for key, v in raw.get("objects", {}).items())
    return LoopConfig(**raw["attempts"], **raw["geometry"], **raw["reset"], **raw.get("judge", {}), objects=objects)
