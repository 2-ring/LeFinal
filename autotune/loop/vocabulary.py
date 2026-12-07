"""The small, fixed sub-goal vocabulary. Consistent wording = consistent training labels.

    move the open gripper above the <obj>
    grasp the <obj>                 (close on it and lift it clear of the table)
    lift the <obj>
    place the <obj> on the <target> / place the <obj> in the <target>
    place the <obj> at (<x>, <y>)   (reset tasks only; never a training label)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

KINDS = ("above", "grasp", "lift", "place", "place_at")
_PATTERNS = [
    ("above", re.compile(r"^move the open gripper above the (?P<obj>[a-z ]+)$")),
    ("grasp", re.compile(r"^grasp the (?P<obj>[a-z ]+)$")),
    ("lift", re.compile(r"^lift the (?P<obj>[a-z ]+)$")),
    ("place_at", re.compile(r"^place the (?P<obj>[a-z ]+) at \((?P<x>-?[0-9.]+), (?P<y>-?[0-9.]+)\)$")),
    ("place", re.compile(r"^place the (?P<obj>[a-z ]+?) (?P<prep>on|in) the (?P<target>[a-z ]+)$")),
]


@dataclass(frozen=True)
class SubGoal:
    kind: str
    obj: str
    target: str | None = None
    preposition: str | None = None
    at_xy: tuple[float, float] | None = None

    @property
    def text(self) -> str:
        if self.kind == "above":
            return f"move the open gripper above the {self.obj}"
        if self.kind in ("grasp", "lift"):
            return f"{self.kind} the {self.obj}"
        if self.kind == "place":
            return f"place the {self.obj} {self.preposition or 'on'} the {self.target}"
        x, y = self.at_xy
        return f"place the {self.obj} at ({x:.2f}, {y:.2f})"

    @property
    def objects(self) -> list[str]:
        """Objects whose positions the sub-goal depends on (snapshot, judge and reset them)."""
        return [self.obj] + ([self.target] if self.target else [])


def parse(text: str) -> SubGoal | None:
    """The SubGoal for a vocabulary sentence, or None if the text is not in the vocabulary."""
    normalised = " ".join(text.lower().strip().rstrip(".").split())
    for kind, pattern in _PATTERNS:
        match = pattern.match(normalised)
        if match:
            g = match.groupdict()
            if kind == "place_at":
                return SubGoal(kind, g["obj"].strip(), at_xy=(float(g["x"]), float(g["y"])))
            return SubGoal(kind, g["obj"].strip(), (g.get("target") or "").strip() or None, g.get("prep"))
    return None


def reset_task(obj: str, xy: tuple[float, float]) -> str:
    return SubGoal("place_at", obj, at_xy=xy).text
