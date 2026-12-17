"""A live correction is independently usable even if the next cycle crashes."""
import asyncio
import json

import cv2
import numpy as np
import pytest
import pyarrow.parquet as pq

from autotune.tests.station_sdk import require_station_module

require_station_module()

from hebbian_rua import RobotToolCall

from autotune.deploy.laptop.run_cycle import checkpoint_demo
from autotune.learning.data import export
from autotune.learning.data.label import apply_live_verdicts
from autotune.policies.vla.controller import VLAConfig
from autotune.policies.vla.safety import safe_steps
from autotune.policies.vlm.controller import AstraTools
from autotune.robot.recording import runlog
from autotune.robot.recording.recorder import SessionRecorder
from autotune.robot.robot import Session
from autotune.robot.units import Units


def test_demo_rejects_empty_and_multiple_sequences_before_motion():
    tools = object.__new__(AstraTools)
    tools.demo = True

    def sequence(n):
        return RobotToolCall(call_id=str(n), name="action_sequence", arguments={"steps": [{}] * n, "intent": "align"})

    for calls in ([sequence(0)], [sequence(1), sequence(2)]):
        results = asyncio.run(tools.execute(calls))
        assert len(results) == len(calls) and all(r.is_error for r in results)


@pytest.mark.parametrize("success,error,n,eligible", [(True, False, 4, True), (False, False, 4, False),
                                                     (None, False, 4, False), (True, True, 4, False),
                                                     (True, False, 5, False)])
def test_only_verified_final_sequence_eligible(success, error, n, eligible):
    actions = [{"arguments": {"steps": [{}] * n}}] * 2
    segments = [dict(index=i, start_ns=i, end_ns=i+1, controller="astra", is_error=error) for i in range(2)]
    live = [dict(controller="astra", phase="demo", started_ns=0, finished_ns=2, verdict={"success": success})]
    apply_live_verdicts(segments, actions, live)
    assert [s["training_eligible"] for s in segments] == [False, eligible]
    assert segments[0]["verdict"]["success"] is None


@pytest.mark.parametrize("continuous,legacy_gripper", [(False, False), (True, False), (False, True)])
def test_live_checkpoint_and_later_failure(tmp_path, monkeypatch, continuous, legacy_gripper):
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    anchor = 1700000000000000000
    trace = trace_dir / f"controller-{anchor}-trace.jsonl"
    trace.write_text("old record\n")
    monkeypatch.setattr(runlog, "station_trace_dirs", lambda: [trace_dir])
    monkeypatch.setattr(export, "SHARDS", tmp_path / "shards")
    log = runlog.RunLog("test", ["vla", "astra"], ["stand", "wrist"], root=tmp_path)
    if legacy_gripper:
        meta = json.loads((log.dir / "meta.json").read_text())
        meta.pop("gripper_encoder_center")
        meta["rua_profile"] = "[gripper]\nclosed_position_radians = 0.0\n"
        log.write("meta.json", meta)
    session = Session(None, None, log)
    log.recorder = SessionRecorder(None, log.dir, log.cameras)
    cv2.imwrite(str(log.dir / "frame.jpg"), np.zeros((32, 32, 3), np.uint8))

    def collect(cycle):
        start = anchor + cycle * 6_000_000_000
        with trace.open("a") as f:
            for i in range(250):
                t = start + i * 20_000_000
                # Four seconds of thinking between align and lift. In cycle 2 the arm
                # moves and returns to the exact same pose during that hold.
                q = [min(i, 32) * 0.002 + max(0, i - 232) * 0.002] * 5
                measured = q.copy()
                if cycle == 2 and 100 <= i <= 120:
                    measured[2] += 0.1
                f.write(json.dumps(dict(seconds=cycle * 6 + i / 50, positions=measured, command=q)) + "\n")
                log.recorder._line("state.jsonl", dict(t_ns=t, gripper_opening=1.0))
                for camera in log.cameras:
                    log.recorder._line("frames.jsonl", dict(t_ns=t, camera=camera, file="frame.jpg"))
        goal = f"correction {cycle}"
        reviews = []
        for n, intent in enumerate(["miss", "align", "lift"], 1):
            t = start + (n - 1) * 320_000_000 + (4_000_000_000 if n == 3 else 0)
            data = {"intent": intent, "corrective_demo": True}
            verdict = {"success": n == 3, "sequence_success": n > 1}
            if continuous:
                data.update(sequence=n, demo_started_ns=start, call_id=f"{cycle}-{n}")
                reviews.append(dict(call_id=data["call_id"], started_ns=t, finished_ns=t+300_000_000,
                                    goal=goal, intent=intent, verdict=verdict))
            else:
                log.append("attempts.jsonl", dict(controller="astra", phase="demo", started_ns=t,
                                                 finished_ns=t+310_000_000, goal=goal, demo_try=n, cycle=cycle,
                                                 details={"intent": intent}, verdict=verdict))
            log.action(name="action_sequence", subgoal=goal, started_ns=t, finished_ns=t+300_000_000,
                       text="ok", is_error=False, controller="astra", data=data,
                       arguments={"steps": [{}] * (6 if continuous else 4)})
        if continuous:
            log.append("attempts.jsonl", dict(controller="astra", phase="demo", started_ns=start,
                                             finished_ns=t+310_000_000, goal=goal, cycle=cycle,
                                             details=dict(demo_started_ns=start, sequences=3),
                                             verdict={"success": True}))
        summary = {"cycle": cycle, "demo": {"started_ns": start if continuous else t}}

        async def finish_reviews():
            for row in reversed(reviews):
                await asyncio.sleep(0)
                log.append("sequence_verdicts.jsonl", row)

        asyncio.run(checkpoint_demo(session, summary, [finish_reviews()]))
        return export.SHARDS / summary["shard"] / "manifest.json"

    first = collect(1)
    saved = first.read_bytes()
    joined = json.loads(saved)
    assert joined["episodes"] == 1
    align, lift = joined["segments"]
    assert [align["intent"], lift["intent"]] == ["align", "lift"]
    assert align["episode"] == lift["episode"] == 0
    assert lift["boundary"]["joined"] and lift["boundary"]["gap_s"] >= 4
    assert lift["frame_start"] == align["frames"]
    table = pq.read_table(first.parent / "data", columns=["episode_index", "frame_index", "timestamp",
                                                          "action", "observation.state"])
    # A fully open jaw must survive the real Parquet round trip into the tuned controller.
    actions = np.stack(table["action"].to_numpy())
    units = Units.load()
    for key in ("observation.state", "action"):
        values = np.stack(table[key].to_numpy())
        assert np.all(values[:, 5] == np.float32(units.action_limits()[1, 5]))
    steps, _, problem = safe_steps(actions, actions[0], VLAConfig.load(), units=units)
    assert problem is None
    assert np.all(steps[:, 5] == units.action_limits()[1, 5])
    assert table.num_rows == joined["frames"] == align["frames"] + lift["frames"] < 30
    assert set(table["episode_index"].to_pylist()) == {0}
    assert table["frame_index"].to_pylist() == list(range(table.num_rows))
    assert np.allclose(table["timestamp"].to_numpy(), np.arange(table.num_rows) / 30)
    second = collect(2)
    split = json.loads(second.read_text())
    # A disconnected alignment without object progress is dropped for
    # continuous demonstrations. Historical live-only records are unchanged.
    assert split["episodes"] == (1 if continuous else 2)
    episodes = split["segments"]
    assert [s["episode"] for s in episodes] == list(range(split["episodes"]))
    assert episodes[-1]["boundary"]["reason"] == "joint movement"
    assert [s["subgoal"] for s in episodes] == ["correction 2"] * len(episodes)
    assert [s["intent"] for s in episodes] == (["lift"] if continuous else ["align", "lift"])
    assert [s["subgoal_complete"] for s in episodes] == ([True] if continuous else [False, True])
    assert all(s["sequence_success"] for s in episodes)
    assert len((log.dir / f"controller-{trace.name}").read_text().splitlines()) == 500

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted during export")

    monkeypatch.setattr(export, "export", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        collect(3)
    assert first.read_bytes() == saved and second.exists()
    assert len(list(export.SHARDS.glob("*/manifest.json"))) == 2
    for f in log.recorder._files.values():
        f.close()
    log._tools.close()


def test_intent_required_and_logged_before_execution(monkeypatch):
    from types import SimpleNamespace
    from hebbian_rua import RobotToolResult
    from autotune.policies.vlm.agent import AgentRobotTools

    events = []
    tools = object.__new__(AstraTools)
    tools.demo, tools.forced_subgoal = True, "grasp the block"
    tools.log = SimpleNamespace(append=lambda name, row: events.append((name, row)),
                                action=lambda **kwargs: events.append(("logged", kwargs)))

    async def execute(self, calls, wrap, **kwargs):
        events.append(("motion", calls[0].arguments))
        return [RobotToolResult(calls[0], "ok", is_error=False, data={})]

    monkeypatch.setattr(AgentRobotTools, "execute", execute)
    for intent in (None, "   ", 5, "Center jaws"):
        args = {"steps": [{"gripper_opening": 1}], "intent": intent}
        call = RobotToolCall(call_id="one", name="action_sequence", arguments=args)
        result, = asyncio.run(tools.execute([call]))
        if intent != "Center jaws":
            assert result.is_error and not events
    assert [k for k, _ in events] == ["intents.jsonl", "motion", "logged"]
    assert events[0][1]["intent"] == events[2][1]["data"]["intent"] == "Center jaws"
    assert list(events[1][1]) == ["steps"]
    assert events[2][1]["subgoal"] == "grasp the block"


@pytest.mark.parametrize("boundary", ["failure", "unknown", "error", "missing_intent", "cycle", "skipped", "mismatch"])
def test_only_consecutive_verified_progress_is_saved(boundary):
    actions, segments, live = [], [], []
    for i in range(4):
        actions.append(dict(arguments={"steps": [{}]}, data={"intent": f"move {i}"}))
        segments.append(dict(index=i, start_ns=2*i, end_ns=2*i+1, controller="astra",
                             is_error=False, subgoal="grasp the block"))
        live.append(dict(controller="astra", phase="demo", cycle=1, demo_try=i+1, goal="grasp the block",
                         started_ns=2*i, finished_ns=2*i+1, details={"intent": f"move {i}"},
                         verdict={"success": i == 3, "sequence_success": True}))
    if boundary == "failure":
        live[1]["verdict"]["sequence_success"] = False
    elif boundary == "unknown":
        live[1]["verdict"]["sequence_success"] = None
    elif boundary == "error":
        segments[1]["is_error"] = True
    elif boundary == "missing_intent":
        live[1]["details"].clear()
    elif boundary == "cycle":
        live[0]["cycle"] = live[1]["cycle"] = 0
    elif boundary == "skipped":
        live[2]["demo_try"], live[3]["demo_try"] = 4, 5
    elif boundary == "mismatch":
        live[1]["details"]["intent"] = "rewritten after motion"
    apply_live_verdicts(segments, actions, live[:-1])
    assert not any(s.get("training_eligible") for s in segments)
    apply_live_verdicts(segments, actions, live)
    assert [s["index"] for s in segments if s["training_eligible"]] == [2, 3]
    assert segments[2]["verdict"]["success"] is False
    live[-1]["verdict"]["sequence_success"] = False
    apply_live_verdicts(segments, actions, live)
    assert not any(s["training_eligible"] for s in segments)
