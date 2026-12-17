"""A dry-run cycle end to end with no robot, no VLM and no Molmo server: real orchestration,
real calibration geometry and run-folder writing; fakes for the robot, the VLM answers and the VLA."""
import asyncio
import json
import time

import numpy as np

from autotune.judging.verifier import Verdict
from autotune.loop.cycle import run_cycle
from autotune.policies.controller import AttemptResult
from autotune.robot.recording.runlog import RunLog
from autotune.robot.robot import Observation, Session
from autotune.robot.sensing.camera_model import CameraModel

CAMERA = CameraModel.load()
BLOCK = np.array([0.30, -0.05, 0.035])
PLATE = np.array([0.25, 0.15, 0.015])


class FakeRobot:
    cameras = ["stand", "wrist"]
    camera_model = CAMERA

    def __init__(self, tool):
        self.tool = tool

    async def check(self):
        return []

    async def observe(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        return Observation(time.time_ns(), np.array([0.0, -1.6, 1.6, 0.2, 0.2]), 0.9,
                           {"stand": image, "wrist": image}, {"stand": time.time_ns()}, self.tool)


def fake_ask(prompt, images, effort="low"):
    if "planning a robot arm" in prompt:
        return {"done": False, "subgoal": "grasp the purple block", "reason": "block first", "success_check": "held"}
    objects = []
    for name, xyz in (("purple block", BLOCK), ("green plate", PLATE)):
        if name in prompt:
            u, v = CAMERA.project(xyz[None])[0]
            objects.append({"name": name, "visible": True, "x_px": float(u), "y_px": float(v)})
    return {"objects": objects}


class DryVLA:
    name = "vla"
    cfg = type("Cfg", (), {"deployment": "lefinal-so101"})()

    async def attempt(self, session, goal, max_seconds=None):
        t = time.time_ns()
        return AttemptResult("vla", goal, t, time.time_ns(), "2 chunks, 0 streamed steps (dry run)", "time_limit",
                             {"dry_run": True})


class NoMotion:
    name = "astra"

    async def attempt(self, session, goal, max_seconds=None):
        raise AssertionError("a dry run must not reach the demo or reset")


def run(tmp_path, tool, subgoal=None, vlm_says=False, seen=None, cfg=None, history=None):
    log = RunLog("put the block on the plate", ["vla", "astra"], ["stand", "wrist"], root=tmp_path)
    session = Session(FakeRobot(tool), None, log, {})

    def vlm(*args, **kwargs):
        if seen is not None:
            seen.append(kwargs.get("evidence"))
        return Verdict(vlm_says, "vlm decided", "none")

    summary = asyncio.run(run_cycle(session, "put the block on the plate", vla=DryVLA(), astra=NoMotion(),
                                    reset_controller=NoMotion(), subgoal=subgoal, history=history, dry_run=True, ask=fake_ask,
                                    vlm_verify=vlm, cfg=cfg))
    phases = [json.loads(line) for line in (log.dir / "attempts.jsonl").read_text().splitlines()]
    return summary, phases, log


def test_dry_cycle_proposes_snapshots_and_stops_before_reset(tmp_path):
    summary, phases, log = run(tmp_path, tool=(0.30, -0.05, 0.20))
    assert [p["phase"] for p in phases] == ["proposal", "snapshot", "vla_attempt", "reset", "demo", "cycle"]
    assert phases[0]["subgoal"] == "grasp the purple block" and phases[0]["check"]["check"] == "grasp"
    located = phases[1]["objects"]["purple block"]
    assert located["visible"] and np.allclose(located["xyz"], BLOCK, atol=1e-6)
    assert (log.dir / "snapshots" / "cycle1-start.json").exists()
    assert phases[2]["checkpoint"] == "lefinal-so101" and phases[2]["verdict"]["source"] == "vlm"  # no gripper command
    assert phases[3]["skipped"] == "dry run" and summary["outcome"] == "dry_run_stopped_before_reset"


def test_the_vlm_decides_with_geometry_as_evidence(tmp_path):
    seen = []
    goal = "move the open gripper above the purple block"
    from dataclasses import replace
    from autotune.loop import config as loop_config
    with_geometry = replace(loop_config.load(), judge_with_geometry=True)
    summary, phases, _ = run(tmp_path, tool=(0.305, -0.05, 0.10), subgoal=goal, vlm_says=False, seen=seen,
                             cfg=with_geometry)
    vla = next(p for p in phases if p["phase"] == "vla_attempt")
    assert vla["verdict"]["source"] == "vlm" and vla["verdict"]["success"] is False   # geometry looked fine; VLM said no
    assert any("0.5 cm from the purple block in the table plane" in line for line in seen[0])
    assert vla["verdict"]["geometry"]["geometry_suggests"] is True
    seen_default = []
    (tmp_path / "default").mkdir()
    run(tmp_path / "default", tool=(0.305, -0.05, 0.10), subgoal=goal, seen=seen_default)
    assert not seen_default[0]                                                        # default: images only
    (tmp_path / "yes").mkdir()
    summary, phases, _ = run(tmp_path / "yes", tool=(0.40, -0.05, 0.10), subgoal=goal, vlm_says=True)
    assert summary["outcome"] == "vla_succeeded"                                      # VLM said yes


def test_a_sub_goal_that_keeps_failing_stops_the_task(tmp_path):
    failed = {"subgoal": "grasp the purple block", "by": "astra", "success": False}
    summary, phases, _ = run(tmp_path, tool=(0.30, -0.05, 0.20), history=[failed, failed])
    assert summary["outcome"] == "retry_cap" and "2 times in a row" in summary["reason"]
    assert [p["phase"] for p in phases] == ["proposal", "task_stopped", "cycle"]      # stopped before any attempt
    (tmp_path / "once").mkdir()
    summary, _, _ = run(tmp_path / "once", tool=(0.30, -0.05, 0.20), history=[failed])
    assert summary["outcome"] == "dry_run_stopped_before_reset"                       # one failure: retry allowed
    (tmp_path / "between").mkdir()
    done = {"subgoal": "grasp the purple block", "by": "vla", "success": True}
    summary, _, _ = run(tmp_path / "between", tool=(0.30, -0.05, 0.20), history=[failed, done, failed])
    assert summary["outcome"] == "dry_run_stopped_before_reset"                       # not consecutive


def test_the_proposer_is_told_to_change_approach():
    from autotune.loop import config as loop_config
    from autotune.loop.propose import propose
    prompts = []

    def ask(prompt, images, effort="low"):
        prompts.append(prompt)
        return {"done": False, "subgoal": "lift the purple block", "reason": "", "success_check": ""}

    failed = {"subgoal": "move the open gripper above the purple block", "by": "astra", "success": False}
    propose("t", {}, [failed, failed], loop_config.load(), ask)
    assert "failed 2 times in a row" in prompts[0] and "Do NOT propose it again" in prompts[0]
    propose("t", {}, [], loop_config.load(), ask)
    assert "in a row" not in prompts[1] and "just failed" not in prompts[1]


def test_snapshot_warns_about_objects_hard_to_reach():
    from autotune.loop import config as loop_config
    from autotune.loop.scene import ObjectFix
    from autotune.loop.snapshot import reach_notes
    cfg = loop_config.load()
    fixes = {"near": ObjectFix("near", True, (1, 1), 0.035, (0.25, 0.0, 0.035)),
             "on the plate": ObjectFix("on the plate", True, (1, 1), 0.035, (0.18, 0.27, 0.035)),
             "far": ObjectFix("far", True, (1, 1), 0.035, (0.40, 0.10, 0.035)),
             "held": ObjectFix("held", True, None, 0.0, (0.40, 0.10, 0.2))}     # at the gripper: not judged
    reach, warnings = reach_notes(fixes, cfg)
    assert set(reach) == {"near", "on the plate", "far"} and reach["near"]["in_band"]
    assert reach["near"]["straight_down_hover_m"] >= cfg.comfortable_hover_m
    assert reach["on the plate"]["in_band"] and reach["on the plate"]["straight_down_hover_m"] < 0.06
    assert not any("near" in w for w in warnings)
    assert any("on the plate" in w and "hover lower or approach tilted" in w for w in warnings)
    assert any("far" in w and "outside the reach band" in w for w in warnings)


def test_reach_warnings_reach_the_snapshot_and_the_proposer(tmp_path):
    from autotune.loop import config as loop_config
    from autotune.loop.propose import propose
    global BLOCK
    saved, BLOCK = BLOCK, np.array([0.18, 0.27, 0.035])          # the block on the plate, far to the side
    try:
        summary, phases, _ = run(tmp_path, tool=(0.30, -0.05, 0.20))
    finally:
        BLOCK = saved
    assert any("purple block" in w for w in phases[1]["warnings"]) and summary["reach_warnings"]
    prompts = []

    def ask(prompt, images, effort="low"):
        prompts.append(prompt)
        return {"done": False, "subgoal": "grasp the purple block", "reason": "", "success_check": ""}

    history = [{"subgoal": "grasp the purple block", "by": "vla", "success": True,
                "reach": summary["reach_warnings"]}]
    propose("t", {}, history, loop_config.load(), ask)
    assert "Reach (from the latest snapshot" in prompts[0] and summary["reach_warnings"][0] in prompts[0]


def test_reach_estimate_matches_the_arm():
    from autotune.robot.sensing.reach import max_down_height
    assert max_down_height(0.22) > 0.10                     # comfortable in front of the base
    assert max_down_height(0.32) < 0.10                     # far: only a low straight-down hover
    assert max_down_height(0.45) is None


class ScriptedController:
    def __init__(self, name, stop):
        self.name, self.stop, self.budgets = name, stop, []

    async def attempt(self, session, goal, max_seconds):
        assert goal == "grasp the purple block"
        self.budgets.append(max_seconds)
        details = {"sequences": 4} if self.name == "astra" else {}
        return AttemptResult(self.name, goal, time.time_ns(), time.time_ns(), self.name, self.stop, details)


def run_checked_cycle(tmp_path, monkeypatch, verdicts, *, stop="finished", vla_stop="time_limit"):
    from importlib import import_module
    attempts = import_module("autotune.loop.attempt")
    monkeypatch.setattr(attempts, "SETTLE_S", 0)
    answers = iter(verdicts)

    def verify(*args, **kwargs):
        assert kwargs.get("intent") is None
        answer = next(answers)
        return answer if isinstance(answer, Verdict) else Verdict(answer, "checked")

    vla, astra = ScriptedController("vla", vla_stop), ScriptedController("astra", stop)
    log = RunLog("test", ["vla", "astra"], ["stand", "wrist"], root=tmp_path)
    session = Session(FakeRobot((0.30, -0.05, 0.20)), None, log)
    result = asyncio.run(run_cycle(session, "test", vla=vla, astra=astra, reset_controller=NoMotion(),
                                   ask=fake_ask, vlm_verify=verify))
    return result, vla.budgets, astra.budgets


def test_early_molmo_success_returns_without_demo(tmp_path, monkeypatch):
    result, windows, demos = run_checked_cycle(tmp_path, monkeypatch, [False, True])
    assert windows == [3, 3] and not demos
    assert result["outcome"] == "vla_succeeded"


def test_overall_placement_ends_molmo_before_retry_or_takeover(tmp_path, monkeypatch):
    placed = Verdict(False, "No longer grasping", task_done=True, task_evidence="Released onto plate")
    result, windows, demos = run_checked_cycle(tmp_path, monkeypatch, [False] * 3 + [placed])
    assert windows == [3] * 4 and not demos
    assert result["outcome"] == "task_done" and result["completed_by"] == "vla"
    assert result["reason"] == placed.task_evidence and result["vla"]["success"] is False
    rows = [json.loads(line) for line in next(tmp_path.rglob("attempts.jsonl")).read_text().splitlines()]
    assert rows[-2]["verdict"]["task_done"] and rows[-1]["outcome"] == "task_done"
    assert not any(row["phase"] in ("reset", "demo") for row in rows)


def test_astra_can_finish_task_without_passing_subgoal(tmp_path, monkeypatch):
    placed = Verdict(False, task_done=True, task_evidence="Released onto plate")
    result, windows, demos = run_checked_cycle(tmp_path, monkeypatch, [False] * 5 + [placed], stop="time_limit")
    assert windows == [3] * 5 and demos == [180]
    assert result["outcome"] == "task_done" and result["completed_by"] == "astra"
    assert result["demo"]["success"] is False


def test_fault_takes_priority_over_visible_completion(tmp_path, monkeypatch):
    placed = Verdict(True, task_done=True, task_evidence="Released onto plate")
    result, _, demos = run_checked_cycle(tmp_path, monkeypatch, [placed], vla_stop="fault")
    assert result["outcome"] == "controller_fault" and not demos
    result, _, _ = run_checked_cycle(tmp_path / "astra", monkeypatch, [False] * 5 + [placed], stop="fault")
    assert result["outcome"] == "controller_fault"


def test_molmo_refusal_allows_astra_after_failed_verification(tmp_path, monkeypatch):
    result, windows, demos = run_checked_cycle(tmp_path, monkeypatch, [False, True], vla_stop="refused")
    assert windows == [3] and demos == [180]
    assert result["outcome"] == "demo_succeeded"


def test_molmo_fault_blocks_astra(tmp_path, monkeypatch):
    result, windows, demos = run_checked_cycle(tmp_path, monkeypatch, [False], vla_stop="fault")
    assert windows == [3] and not demos
    assert result["outcome"] == "controller_fault"


def test_trip_during_verification_blocks_fallback(tmp_path, monkeypatch):
    async def tripped(self):
        return ["active trip: 6"]

    monkeypatch.setattr(FakeRobot, "check", tripped)
    result, windows, demos = run_checked_cycle(tmp_path, monkeypatch, [False], vla_stop="refused")
    assert windows == [3] and not demos
    assert result["outcome"] == "controller_fault"


def test_all_checks_then_one_continuous_demo(tmp_path, monkeypatch):
    result, windows, demos = run_checked_cycle(tmp_path, monkeypatch, [False] * 5 + [True])
    assert windows == [3] * 5
    assert demos == [180]
    assert result["outcome"] == "demo_succeeded" and result["demo"]["sequences"] == 4


def test_final_verdict_overrides_controller_finish(tmp_path, monkeypatch):
    result, _, demos = run_checked_cycle(tmp_path, monkeypatch, [False] * 6)
    assert demos == [180]
    assert result["outcome"] == "demo_failed"


def test_fault_never_retries(tmp_path, monkeypatch):
    result, _, demos = run_checked_cycle(tmp_path, monkeypatch, [False] * 6, stop="fault")
    assert demos == [180] and result["outcome"] == "controller_fault"
