"""Put the scene back to a snapshot after a failed attempt.

plan() is pure: for each object in the snapshot it decides nothing / an Astra reset task
("place the <obj> at (x, y)") / a human request. Containers (objects with a footprint, e.g. the
plate or bin) and anything out of the reach band or not found go to the human, in one batch.
execute() carries out a plan on the robot: Astra moves objects (tagged controller="reset"), the
human request is shown and confirmed on stdin, the arm returns to the snapshot joints exactly, and
the restored state is checked against the snapshot.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from autotune.loop.config import LoopConfig


@dataclass
class ResetPlan:
    moves: list[dict] = field(default_factory=list)    # {"object", "from", "to"}: Astra place-at tasks
    human: list[dict] = field(default_factory=list)    # {"object", "reason", "to"}: one batched request
    in_place: list[str] = field(default_factory=list)

    @property
    def needs_human(self) -> bool:
        return bool(self.human)

    def to_dict(self) -> dict:
        return asdict(self)


def in_reach(xyz, cfg: LoopConfig) -> bool:
    r = float(np.hypot(xyz[0], xyz[1]))
    return cfg.reach_min_m <= r <= cfg.reach_max_m


def plan(snapshot: dict[str, tuple | None], current: dict[str, tuple | None], cfg: LoopConfig) -> ResetPlan:
    result = ResetPlan()
    for name, home in snapshot.items():
        if home is None:  # it was not located at the start; nothing to restore it to
            continue
        now = current.get(name)
        spec = cfg.object(name)
        if now is None:
            result.human.append({"object": name, "reason": "not found", "to": list(home)})
        elif np.hypot(now[0] - home[0], now[1] - home[1]) <= cfg.object_tolerance_m:
            result.in_place.append(name)
        elif spec is not None and spec.container:
            result.human.append({"object": name, "reason": "container moved", "to": list(home)})
        elif not (in_reach(now, cfg) and in_reach(home, cfg)):
            result.human.append({"object": name, "reason": "outside the reach band", "to": list(home)})
        else:
            result.moves.append({"object": name, "from": list(now), "to": list(home)})
    return result


def restored(snapshot_positions: dict, current: dict, snapshot_joints, joints, cfg: LoopConfig) -> list[str]:
    """Problems that make the scene differ from the snapshot (empty = restored)."""
    problems = []
    for name, home in snapshot_positions.items():
        if home is None:
            continue
        now = current.get(name)
        if now is None:
            problems.append(f"{name} not found")
        elif np.hypot(now[0] - home[0], now[1] - home[1]) > cfg.object_tolerance_m:
            problems.append(f"{name} is {100 * np.hypot(now[0] - home[0], now[1] - home[1]):.1f} cm from its start")
    error = float(np.abs(np.asarray(joints) - np.asarray(snapshot_joints)).max())
    if error > cfg.joint_tolerance_rad:
        problems.append(f"arm joints {error:.3f} rad from the start pose")
    return problems


def help_image(stand_bgr: np.ndarray, plan_: ResetPlan, camera) -> np.ndarray:
    """The stand image with each requested object's target marked and numbered."""
    image = stand_bgr.copy()
    for i, item in enumerate(plan_.human, 1):
        u, v = camera.project(np.asarray(item["to"], float)[None])[0].astype(int)
        cv2.drawMarker(image, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 36, 3)
        cv2.putText(image, f"{i}: {item['object']}", (int(u) + 12, int(v) - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2, cv2.LINE_AA)
    return image


def request_help(plan_: ResetPlan, stand_bgr: np.ndarray, camera, log, ask_input=input) -> None:
    """Show one batched request (image + list), then wait for the human to confirm on stdin."""
    path = log.dir / "snapshots" / f"help-{len(list((log.dir / 'snapshots').glob('help-*.jpg')))}.jpg"
    cv2.imwrite(str(path), help_image(stand_bgr, plan_, camera))
    lines = [f"  {i}. move the {h['object']} to the red cross {i} ({h['reason']}; "
             f"x={h['to'][0]:.2f} m, y={h['to'][1]:.2f} m)" for i, h in enumerate(plan_.human, 1)]
    print("\nHuman help needed (one request):\n" + "\n".join(lines) + f"\n  Targets marked in {path}", flush=True)
    ask_input("Press Enter when done... ")
    log.append("attempts.jsonl", {"phase": "help_request", "items": plan_.human, "image": str(path.relative_to(log.dir))})


async def execute(session, plan_: ResetPlan, snapshot, reset_controller, cfg: LoopConfig, relocate, ask_input=input) -> dict:
    """Carry out a reset plan; returns a record of what was done and whether the scene is restored."""
    from autotune.loop.attempt import attempt
    from autotune.loop.vocabulary import reset_task

    robot, record = session.robot, {"plan": plan_.to_dict(), "tasks": []}
    for move in plan_.moves:
        goal = reset_task(move["object"], (move["to"][0], move["to"][1]))
        result = await attempt(session, reset_controller, goal, cfg.reset_max_seconds, tags={"phase": "reset_task"})
        record["tasks"].append({"goal": goal, "stopped_by": result.stopped_by, "success": result.success})
        if result.stopped_by == "fault":
            return {**record, "restored": False, "problems": [result.report]}
    if plan_.needs_human:
        obs = await robot.observe()
        request_help(plan_, obs.images["stand"], robot.camera_model, session.log, ask_input)
    move = await session.lease.arm(session.arm).move_to_joints(list(snapshot.joints), max_joint_speed=0.6)
    record["arm"] = {"outcome": move.outcome, "detail": (move.detail or "")[:200]}
    obs = await robot.observe()
    current = await relocate(obs, list(snapshot.objects))
    record["problems"] = restored(snapshot.positions(), current, snapshot.joints, obs.joints, cfg)
    record["restored"] = not record["problems"]
    return record
