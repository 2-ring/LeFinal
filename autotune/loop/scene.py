"""Where are the named objects? Astra points in the stand image; the calibrated camera converts.

Astra returns the pixel of each object's top centre (or "not visible"); the ray through that pixel
meets the plane at the object's known height (config/loop.toml), giving its robot-frame position.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from autotune.loop.config import LoopConfig
from autotune.robot.sensing.camera_model import CameraModel

PROMPT = """You are locating objects for a robot arm. The image is the fixed stand camera, {w}x{h} pixels
(x from the left edge, y from the top edge). For each object below, give the pixel of the centre of
its TOP surface (for a flat object such as a plate: its centre). If it is not visible, say so.
Objects: {names}
Answer in JSON: {{"objects": [{{"name": "<as given>", "visible": true, "x_px": <int>, "y_px": <int>}}, ...]}}"""


@dataclass
class ObjectFix:
    name: str
    visible: bool
    pixel: tuple[float, float] | None = None
    height_m: float = 0.0
    xyz: tuple[float, float, float] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def to_fixes(answer: dict, names: list[str], image_size: tuple[int, int], camera: CameraModel,
             cfg: LoopConfig) -> dict[str, ObjectFix]:
    """Turn Astra's pointing answer into robot-frame fixes (pure geometry; testable offline)."""
    w, h = image_size
    by_name = {str(o.get("name", "")).lower(): o for o in answer.get("objects", []) if isinstance(o, dict)}
    fixes = {}
    for name in names:
        o = by_name.get(name.lower())
        height = cfg.height(name)
        if not o or o.get("visible") is not True or not all(isinstance(o.get(k), (int, float)) for k in ("x_px", "y_px")):
            fixes[name] = ObjectFix(name, False, height_m=height)
            continue
        u, v = float(o["x_px"]), float(o["y_px"])
        if not (0 <= u < w and 0 <= v < h):
            fixes[name] = ObjectFix(name, False, (u, v), height)
            continue
        xyz = camera.pixel_to_plane(u * camera.width / w, v * camera.height / h, height)
        fixes[name] = ObjectFix(name, True, (u, v), height, tuple(float(c) for c in xyz))
    return fixes


def locate(stand_bgr: np.ndarray, names: list[str], camera: CameraModel, cfg: LoopConfig, ask=None) -> dict[str, ObjectFix]:
    """Locate the named objects in a stand image (one VLM call)."""
    if ask is None:
        from autotune.policies.vlm.ask import ask_json as ask
    h, w = stand_bgr.shape[:2]
    answer = ask(PROMPT.format(w=w, h=h, names=", ".join(names)), {"stand": stand_bgr}, effort=cfg.proposer_effort)
    return to_fixes(answer, names, (w, h), camera, cfg)


def positions(fixes: dict[str, ObjectFix]) -> dict[str, tuple[float, float, float] | None]:
    return {name: (fix.xyz if fix.visible else None) for name, fix in fixes.items()}
