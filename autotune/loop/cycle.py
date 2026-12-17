"""Give Molmo short windows, then Astra one continuous demonstration with a final subgoal check."""

from __future__ import annotations

import asyncio
import json
import time

from autotune.judging import geometry
from autotune.judging.verifier import verify as vlm_verify_default
from autotune.loop import config as loop_config
from autotune.loop import reset, scene, snapshot
from autotune.loop.attempt import attempt
from autotune.loop.propose import check_spec, failing_streak, propose
from autotune.loop.vocabulary import SubGoal, parse
from autotune.robot.robot import stationary_view


def last_commanded_gripper(run_dir, since_ns: int) -> float | None:
    """The latest gripper command (RUA gripper command or VLA stream goal) since `since_ns`, as an opening."""
    from autotune.robot.units import GripperTravel

    travel = GripperTravel.for_run(run_dir)
    latest = (since_ns - 1, None)
    for name, time_key, value in (("commands.jsonl", "accepted_unix_nano", None), ("stream_goals.jsonl", "t_ns", "gripper_opening")):
        path = run_dir / name
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = int(record.get(time_key) or 0)
            if value is None:
                command = record.get("command") or {}
                if command.get("kind") != "gripper" or command.get("target_angle_radians") is None:
                    continue
                opening = travel.opening(command["target_angle_radians"])
            else:
                opening = record.get(value)
            if opening is not None and t >= latest[0]:
                latest = (t, float(opening))
    return latest[1]


def make_judge(goal: SubGoal, start: snapshot.Snapshot, session, cfg, task: str, ask=None, vlm_verify=None):
    """The VLM decides; geometry (re-located objects, tool pose, gripper) is passed to it as evidence."""
    camera = session.robot.camera_model
    vlm_verify = vlm_verify or vlm_verify_default

    async def judge(before, after, result):
        fixes = await asyncio.to_thread(scene.locate, after.images["stand"], goal.objects, camera, cfg, ask)
        commanded = last_commanded_gripper(session.log.dir, result.started_ns)
        lines, measurements = geometry.evidence(goal, start.positions(), scene.positions(fixes), after.tool,
                                                commanded, after.gripper, cfg)
        verdict = await asyncio.to_thread(vlm_verify, goal.text, before.images, after.images,
                                          robot_result=result.report, task=task,
                                          evidence=lines if cfg.judge_with_geometry else ())
        verdict.geometry = {**measurements, "evidence": lines,
                            "objects_after": {n: f.to_dict() for n, f in fixes.items()}, "tool_after": after.tool}
        return verdict
    return judge


async def run_cycle(session, task: str, *, vla, astra, reset_controller, subgoal: str | None = None,
                    history: list[dict] | None = None, cycle: int = 1, dry_run: bool = False, cfg=None,
                    ask=None, vlm_verify=None, ask_input=input) -> dict:
    cfg = cfg or loop_config.load()
    if min(cfg.vla_check_seconds, cfg.vla_max_seconds, cfg.astra_max_seconds) <= 0:
        raise ValueError("control budgets and check interval must be positive")
    robot, log = session.robot, session.log
    tag = {"cycle": cycle}
    summary = {"phase": "cycle", **tag, "task": task, "dry_run": dry_run, "started_ns": time.time_ns()}

    # 1. PROPOSE
    obs = await stationary_view(session)
    if subgoal:
        goal = parse(subgoal)
        if goal is None:
            raise ValueError(f"{subgoal!r} is not in the sub-goal vocabulary (see autotune/loop/vocabulary.py)")
        proposal = {"source": "given", "subgoal": goal.text, "check": check_spec(goal, cfg)}
    else:
        p = await asyncio.to_thread(propose, task, obs.images, history or [], cfg, ask)
        if p.done:
            log.append("attempts.jsonl", {"phase": "proposal", **tag, "done": True, "reason": p.reason})
            return {**summary, "outcome": "task_done", "reason": p.reason}
        goal = p.subgoal
        proposal = {"source": "astra", **p.to_dict(), "subgoal": goal.text}
    log.append("attempts.jsonl", {"phase": "proposal", **tag, **proposal})
    print(f"[cycle {cycle}] sub-goal: {goal.text}", flush=True)
    summary["subgoal"] = goal.text
    failed, count = failing_streak(history or [])
    if failed == goal.text and count >= cfg.max_same_subgoal_failures:
        reason = (f"\"{goal.text}\" failed {count} times in a row (max_same_subgoal_failures = "
                  f"{cfg.max_same_subgoal_failures}) and was proposed again; stopping the task")
        log.append("attempts.jsonl", {"phase": "task_stopped", **tag, "subgoal": goal.text, "reason": reason})
        print(f"[cycle {cycle}] {reason}", flush=True)
        return _finish(log, {**summary, "outcome": "retry_cap", "reason": reason})

    # 2. SNAPSHOT (an object the arm is holding is located at the gripper, not projected onto the table)
    fixes = await locate_scene(obs, goal.objects, held_objects(history or []), robot, cfg, ask)
    start = snapshot.take(obs, fixes, log, f"cycle{cycle}-start", cfg)
    log.append("attempts.jsonl", {"phase": "snapshot", **tag, **start.to_dict()})
    summary["reach_warnings"] = start.warnings
    for warning in start.warnings:
        print(f"[cycle {cycle}] reach: {warning}", flush=True)
    missing = [n for n, f in fixes.items() if not f.visible]
    if missing:
        print(f"[cycle {cycle}] not located at the start: {missing} (geometric checks for them fall back to the VLM)")

    # 3-4. VLA ATTEMPT + JUDGE
    judge = make_judge(goal, start, session, cfg, task, ask, vlm_verify)
    checkpoint = getattr(getattr(vla, "cfg", None), "deployment", None)
    # Close the stream and hold while judging. A positive verdict then describes the
    # actual handoff pose. Never resume a stale action chunk after a check.
    remaining, checks = cfg.vla_max_seconds, 0
    while remaining > 0:
        window = min(cfg.vla_check_seconds, remaining)
        checks += 1
        remaining -= window
        vla_result = await attempt(session, vla, goal.text, window, task, judge=judge,
                                   recover_stale_wrist=not dry_run,
                                   tags={"phase": "vla_attempt", **tag, "checkpoint": checkpoint,
                                         "check": checks, "window_s": window})
        print(f"[cycle {cycle}] Molmo check {checks}: {vla_result.verdict.evidence}", flush=True)
        if (dry_run or vla_result.verdict.task_done is True or vla_result.success
                or vla_result.stopped_by not in ("time_limit", "wrist_recovered")):
            break
    summary["vla"] = {"success": vla_result.success, "stopped_by": vla_result.stopped_by,
                      "source": vla_result.verdict.source, "checkpoint": checkpoint, "checks": checks}
    if vla_result.stopped_by == "fault":
        return _finish(log, {**summary, "outcome": "controller_fault"})
    if not dry_run and vla_result.verdict.task_done is True:
        return _task_done(log, summary, vla_result)
    if vla_result.success:
        return _finish(log, {**summary, "outcome": "vla_succeeded"})
    if dry_run:
        log.append("attempts.jsonl", {"phase": "reset", **tag, "skipped": "dry run"})
        log.append("attempts.jsonl", {"phase": "demo", **tag, "skipped": "dry run"})
        return _finish(log, {**summary, "outcome": "dry_run_stopped_before_reset"})

    # 5. RESET (policy "none": continue from the scene as it is; the demo is judged from a fresh snapshot)
    if cfg.policy in ("none", "arm"):
        if cfg.policy == "arm":
            await with_arm_reset(session, start)
        now = await stationary_view(session)
        fixes = await locate_scene(now, goal.objects, held_objects(history or []), robot, cfg, ask)
        start = snapshot.take(now, fixes, log, f"cycle{cycle}-demo-start", cfg)
        log.append("attempts.jsonl", {"phase": "reset", **tag, "policy": cfg.policy, "skipped": True,
                                      "demo_start": start.to_dict()})
        summary["reset"] = {"policy": cfg.policy}
        judge = make_judge(goal, start, session, cfg, task, ask, vlm_verify)
        return await _demo(session, astra, goal, cfg, task, judge, tag, summary, log)

    async def relocate(observation, names):
        found = await asyncio.to_thread(scene.locate, observation.images["stand"], names, robot.camera_model, cfg, ask)
        return scene.positions(found)

    now = await stationary_view(session)
    current = await relocate(now, goal.objects)
    plan = reset.plan(start.positions(), current, cfg)
    record = await reset.execute(session, plan, start, reset_controller, cfg, relocate, ask_input)
    log.append("attempts.jsonl", {"phase": "reset", **tag, **record})
    summary["reset"] = {"restored": record["restored"], "problems": record["problems"],
                        "astra_tasks": len(plan.moves), "human_items": len(plan.human)}
    if not record["restored"]:
        print(f"[cycle {cycle}] reset incomplete: {record['problems']}; skipping the demo", flush=True)
        return _finish(log, {**summary, "outcome": "reset_failed"})

    # 6. ASTRA DEMO from the restored start
    return await _demo(session, astra, goal, cfg, task, judge, tag, summary, log)


async def _demo(session, astra, goal, cfg, task, judge, tag, summary, log) -> dict:
    demo = await attempt(session, astra, goal.text, cfg.astra_max_seconds, task, judge=judge,
                         tags={"phase": "demo", **tag})
    summary["demo"] = {"success": demo.success, "stopped_by": demo.stopped_by,
                       "source": demo.verdict.source, "started_ns": demo.started_ns,
                       "sequences": demo.details.get("sequences", 0)}
    print(f"[cycle {tag['cycle']}] Astra subgoal: {demo.verdict.success} {demo.verdict.evidence}", flush=True)
    if demo.stopped_by in ("fault", "error"):
        return _finish(log, {**summary, "outcome": "controller_fault"})
    if demo.verdict.task_done is True:
        return _task_done(log, summary, demo)
    return _finish(log, {**summary, "outcome": "demo_succeeded" if demo.success else "demo_failed"})


def _task_done(log, summary, result):
    reason = result.verdict.task_evidence
    print(f"[cycle {summary['cycle']}] Overall task complete: {reason}", flush=True)
    return _finish(log, {**summary, "outcome": "task_done", "reason": reason, "completed_by": result.controller})


def held_objects(history: list[dict]) -> set[str]:
    """Objects the arm should be holding: successfully grasped/lifted and not placed since."""
    held: set[str] = set()
    for h in history:
        g = parse(h.get("subgoal") or "")
        if g is None or not h.get("success"):
            continue
        if g.kind in ("grasp", "lift"):
            held.add(g.obj)
        elif g.kind in ("place", "place_at"):
            held.discard(g.obj)
    return held


async def locate_scene(obs, names: list[str], held: set[str], robot, cfg, ask) -> dict:
    """Locate the named objects: held ones at the gripper (RUA tool pose), the rest via the stand camera."""
    on_table = [n for n in names if n not in held]
    fixes = (await asyncio.to_thread(scene.locate, obs.images["stand"], on_table, robot.camera_model, cfg, ask)
             if on_table else {})
    for n in names:
        if n in held and obs.tool is not None:
            fixes[n] = scene.ObjectFix(n, True, None, 0.0, tuple(obs.tool))
    return fixes


async def with_arm_reset(session, start) -> None:
    """Return the arm to the snapshot joints (objects are left where they are)."""
    await session.lease.arm(session.arm).move_to_joints(list(start.joints), max_joint_speed=0.6)


def _finish(log, summary: dict) -> dict:
    summary["finished_ns"] = time.time_ns()
    log.append("attempts.jsonl", summary)
    return summary
