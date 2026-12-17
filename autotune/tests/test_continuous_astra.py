"""Exercise continuous control and the training queue without a robot or API credentials."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import openai
import pytest

from autotune.tests.demo_fixture import demo

from autotune.tests.station_sdk import require_station_module

require_station_module()

from hebbian_rua import RobotToolCall, RobotToolResult, RobotToolSpec
from hebbian_rua.client.llm import openai as adapter

from autotune.judging import sequences
from autotune.judging.verifier import Verdict
from autotune.learning.data.astra_replay import chunks
from autotune.learning.data.label import apply_live_verdicts
from autotune.loop.attempt import attempt
from autotune.policies.vlm import controller
from autotune.robot.recording.runlog import RunLog
from autotune.robot.robot import Session


def test_continuous_conversation_does_not_wait_for_training(tmp_path, monkeypatch):
    log = RunLog("task", ["astra"], ["stand", "wrist"], root=tmp_path)
    robot = SimpleNamespace(arm="arm", station=None, cameras=log.cameras, camera_model=None,
                            observe=AsyncMock(return_value=SimpleNamespace(images={})))
    session = Session(robot, None, log)
    previous, observed, actions = [], [], []
    reviewing, release = threading.Event(), threading.Event()

    def slow_review(run, task, action):
        actions.append(action)
        reviewing.set()
        release.wait(timeout=5)

    async def create(**kwargs):
        previous.append(kwargs["previous_response_id"])
        assert "Verifier:" not in str(kwargs["input"])
        if len(previous) == 2:
            assert await asyncio.to_thread(reviewing.wait, 2)
        return SimpleNamespace(id=str(len(previous)), model_dump=lambda **kw: {})

    class Adapter:
        tools = []

        def __init__(self, tools):
            self.robot = tools

        async def observe(self, **kwargs):
            observed.append(len(previous))
            return SimpleNamespace(message={"view": len(previous)}, revisions={"arm": len(previous)})

        async def execute(self, response, **kwargs):
            if response.id == "3":
                self.robot.finish_reason = "done"
                return SimpleNamespace(messages=[], results=[])
            call = RobotToolCall(call_id=response.id, name="action_sequence",
                                 arguments={"intent": "move " + response.id, "steps": [{}] * 5})
            results = await self.robot.execute([call])
            return SimpleNamespace(messages=[{"result": "ok"}], results=results)

    async def execute(self, calls, wrap, **kwargs):
        assert list(calls[0].arguments) == ["steps"]
        return [await wrap(calls[0], AsyncMock(return_value=RobotToolResult(calls[0], "ok", is_error=False, data={})))]

    tools = object.__new__(controller.AstraTools)
    monkeypatch.setattr(controller.AstraTools, "__init__", lambda self, *args: None)
    monkeypatch.setattr(controller.AstraTools, "map_tools", lambda self, transform: tools)
    monkeypatch.setattr(controller.AstraTools, "context", AsyncMock(return_value={}))
    monkeypatch.setattr(controller.rua_agent.AgentRobotTools, "execute", execute)
    monkeypatch.setattr(controller, "openai_api_key", lambda: "unused")
    monkeypatch.setattr(adapter, "OpenAIRobotTools", Adapter)
    client = AsyncMock()
    client.__aenter__.return_value = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: client)
    monkeypatch.setattr(sequences, "review", slow_review)

    async def run():
        queue = sequences.SequenceReviews(log, "task")
        astra = controller.AstraController(demo=True, on_sequence=queue.submit)
        final_started, allow_final = asyncio.Event(), asyncio.Event()

        async def final(before, after, result):
            final_started.set()
            await allow_final.wait()
            return Verdict(False, "object slipped")

        try:
            job = asyncio.create_task(attempt(session, astra, "lift", 180, judge=final, tags={"phase": "demo"}))
            await asyncio.wait_for(final_started.wait(), 3)
            assert not job.done()
            allow_final.set()
            result = await asyncio.wait_for(job, 1)
            assert result.stopped_by == "finished", result.report
            assert tools.trial_outcome is session.outcome
            assert not result.success and result.details["sequences"] == 2
            assert "intent" not in result.details
            assert previous == [None, "1", "2"] and observed == [0, 1, 2]
            assert reviewing.is_set() and not release.is_set()
        finally:
            release.set()
            await asyncio.gather(*queue.take_pending())

    asyncio.run(run())
    assert [a["data"]["intent"] for a in actions] == ["move 1", "move 2"]
    assert [a["data"]["sequence"] for a in actions] == [1, 2]
    spec = RobotToolSpec("action_sequence", "", {"properties": {"steps": {"maxItems": 12}}})
    assert controller.with_subgoal(spec, demo=True).parameters_schema["properties"]["steps"]["maxItems"] == 12
    log._tools.close()




@pytest.mark.parametrize("progress", [None, {}, {"kind": "lifted", "evidence": " "},
                                      {"kind": "hovered", "evidence": "The fingers moved closer."}])
def test_disconnected_approach_needs_observed_object_progress(progress):
    actions, segments, reviews, final = demo()
    reviews["1"]["verdict"].update(object_progress=progress, scene_effect="No change to the block.")
    reviews["2"]["verdict"]["sequence_success"] = False
    apply_live_verdicts(segments, actions, [final], reviews)
    assert [s["training_eligible"] for s in segments] == [False, False, True]
    assert segments[0]["training_exclusion"] == "no verified object progress before gap"
    assert segments[0]["verdict"]["sequence_success"] is True


def test_progress_must_hold_at_cut_and_each_earlier_episode_is_independent():
    from autotune.learning.data.label import drop_unproductive_prefixes

    gain = dict(kind="lifted", evidence="Block is clear of the table.")
    span = [dict(training_eligible=True, object_progress=gain), dict(training_eligible=True),
            dict(training_eligible=False), dict(training_eligible=True, object_progress=gain),
            dict(training_eligible=False), dict(training_eligible=True), dict(training_eligible=True)]
    drop_unproductive_prefixes(span)
    assert [s["training_eligible"] for s in span] == [False, False, False, True, False, True, True]


def test_bridged_approach_needs_no_standalone_progress(monkeypatch):
    from autotune.learning.data import export

    actions, segments, reviews, final = lowering_demo()
    del reviews["1"]["verdict"]["object_progress"]
    apply_live_verdicts(segments, actions, [final], reviews)
    assert all(s["training_eligible"] for s in segments)
    parts = [(s, [s["index"]], {}) for s in segments]
    for joined, expected in [(True, [[0, 1, 2]]), (False, [[2]])]:
        monkeypatch.setattr(export, "check_pause", lambda *args: dict(joined=joined, reason="gap"))
        groups = export.episode_groups(parts, [0, 1, 2], [0, 1, 2], {})
        assert [[s["index"] for s, _, _ in group] for group in groups] == expected


@pytest.mark.parametrize("issue", ["failed", "pending", "mismatch", "fault", "final_failed", "last_missing"])
def test_reviewed_failure_preserves_progress_but_missing_reviews_reset_it(issue):
    actions, segments, reviews, final = demo()
    if issue == "failed":
        reviews["2"]["verdict"]["sequence_success"] = False
    elif issue == "pending":
        del reviews["2"]
    elif issue == "mismatch":
        reviews["2"]["intent"] = "rewritten"
    elif issue == "fault":
        final["stopped_by"] = "fault"
    elif issue == "final_failed":
        final["verdict"]["success"] = False
    else:
        del reviews["3"]
    apply_live_verdicts(segments, actions, [final], reviews)
    expected = {"failed": [0, 2], "pending": [2], "mismatch": [2]}.get(issue, [])
    assert [s["index"] for s in segments if s["training_eligible"]] == expected


def test_unsubstantiated_uncertainty_still_splits_approach_and_release():
    from autotune.learning.data.export import episode_groups

    actions, segments, reviews, final = demo()
    reviews["2"]["verdict"]["sequence_success"] = None
    apply_live_verdicts(segments, actions, [final], reviews)
    parts = [(s, [s["index"]], {}) for s in segments if s["training_eligible"]]
    assert [p[0]["index"] for p in parts] == [0, 2]
    assert segments[1]["needs_review"]
    groups = list(episode_groups(parts, [0, 1, 2], [0, 0, 0], {}))
    assert [len(g) for g in groups] == [1, 1]
    assert groups[1][0][2]["boundary"] == {"joined": False, "reason": "excluded sequence"}


def lowering_demo():
    actions, segments, reviews, final = demo()
    reviews["2"]["verdict"].update(sequence_success=None, intent_checks=[
        dict(requirement="lower", met=True, evidence="roll moved down"),
        dict(requirement="clear rim", met=None, evidence="view obscured")])
    actions[1]["arguments"]["steps"] = [{}]
    arm = dict(record=dict(phase=dict(completion=dict(outcome="completed"))))
    actions[1]["data"]["result"] = dict(phase=dict(state="completed"), steps=[[arm]])
    return actions, segments, reviews, final


@pytest.mark.parametrize("issue", [None, "failed_check", "no_progress", "stopped", "missing_result",
                                    "two_unknown", "failed_final", "unconfirmed", "tool_error"])
def test_contextual_inclusion_requires_progress_clean_execution_and_completion(issue):
    actions, segments, reviews, final = lowering_demo()
    checks = reviews["2"]["verdict"]["intent_checks"]
    if issue == "failed_check":
        checks.append(dict(requirement="hold", met=False, evidence="roll dropped"))
    elif issue == "no_progress":
        checks[0]["met"] = None
    elif issue == "stopped":
        actions[1]["data"]["result"]["steps"][0][0]["record"]["phase"]["completion"]["outcome"] = "stopped_short"
    elif issue == "missing_result":
        del actions[1]["data"]["result"]
    elif issue == "two_unknown":
        reviews["1"]["verdict"]["sequence_success"] = None
    elif issue == "failed_final":
        final["verdict"]["success"] = False
    elif issue == "unconfirmed":
        reviews["3"]["verdict"]["success"] = False
    elif issue == "tool_error":
        segments[1]["is_error"] = True
    apply_live_verdicts(segments, actions, [final], reviews)
    assert segments[1]["training_eligible"] == (issue is None)
    assert segments[1].get("included_by_context", False) == (issue is None)
    assert segments[1]["needs_review"] and segments[1]["verdict"]["sequence_success"] is None


@pytest.mark.parametrize("break_at", [None, 1, 2])
def test_contextual_motion_requires_continuity_on_both_sides(break_at, monkeypatch):
    from autotune.learning.data import export

    actions, segments, reviews, final = lowering_demo()
    apply_live_verdicts(segments, actions, [final], reviews)
    monkeypatch.setattr(export, "check_pause", lambda feedback, a, b: dict(joined=b != break_at, reason="gap"))
    parts = [(s, [s["index"]], {}) for s in segments if s["training_eligible"]]
    groups = export.episode_groups(parts, [0, 1, 2], [0, 1, 2], {})
    assert [[s["index"] for s, _, _ in group] for group in groups] == (
        [[0, 1, 2]] if break_at is None else [[0], [2]])


@pytest.mark.parametrize("issue", ["error", "bad_action", "missing", "unconfirmed", "failed_final", "failed_intent"])
def test_no_recovery_across_invalid_gaps_or_without_verified_completion(issue):
    actions, segments, reviews, final = demo()
    reviews["2"]["verdict"]["sequence_success"] = None
    if issue == "error":
        reviews["2"]["verdict"]["error"] = "timeout"
    elif issue == "bad_action":
        segments[1]["is_error"] = True
    elif issue == "missing":
        del reviews["3"]
    elif issue == "unconfirmed":
        reviews["3"]["verdict"]["success"] = False
    elif issue == "failed_final":
        final["verdict"]["success"] = False
    else:
        reviews["3"]["verdict"]["sequence_success"] = False
    apply_live_verdicts(segments, actions, [final], reviews)
    assert not segments[0]["training_eligible"] and not segments[1]["training_eligible"]
    assert segments[2]["training_eligible"] == (issue in {"error", "bad_action", "unconfirmed"})


@pytest.mark.parametrize("cleanup", [True, False, None])
def test_verified_completion_excludes_cleanup_even_when_it_passes(cleanup):
    actions, segments, reviews, final = demo()
    reviews["2"]["verdict"]["success"] = True
    reviews["3"]["verdict"]["sequence_success"] = cleanup
    apply_live_verdicts(segments, actions, [final], reviews)
    assert [s["training_eligible"] for s in segments] == [True, True, False]
    assert segments[2]["training_exclusion"] == "after verified completion"
    assert segments[2]["verdict"]["sequence_success"] is cleanup


@pytest.mark.parametrize("issue", ["fault", "failed", "missing", "error", "incomplete", "slip"])
def test_early_completion_cannot_override_loss_or_bad_final_check(issue):
    actions, segments, reviews, final = demo()
    reviews["2"]["verdict"]["success"] = True
    if issue == "fault":
        final["stopped_by"] = "fault"
    elif issue == "failed":
        final["verdict"]["success"] = False
    elif issue == "missing":
        del final["verdict"]
    elif issue == "error":
        final["verdict"]["error"] = "timeout"
    elif issue == "incomplete":
        final["details"]["sequences"] += 1
    else:
        reviews["3"]["verdict"]["success"] = False
    apply_live_verdicts(segments, actions, [final], reviews)
    assert not any(s["training_eligible"] for s in segments)


def test_uncertain_approach_release_and_failed_withdrawal(tmp_path, monkeypatch):
    import numpy as np
    from autotune.learning.data import label

    actions, _, reviews, final = demo()
    reviews["1"]["verdict"].update(sequence_success=None, sequence_evidence="rim obscured")
    reviews["2"]["verdict"]["success"] = True
    reviews["3"]["verdict"]["sequence_success"] = False
    (tmp_path / "clean").mkdir()
    np.savez(tmp_path / "clean/timeline.npz", t_ns=[a["started_ns"] for a in actions])
    monkeypatch.setattr(label, "clean", lambda run, *, recover_state=False: {})
    (tmp_path / "meta.json").write_text(json.dumps({"task": "task"}))
    for name, rows in [("tools.jsonl", actions), ("attempts.jsonl", [final]), (sequences.REVIEWS, reviews.values())]:
        (tmp_path / name).write_text("".join(json.dumps(row)+"\n" for row in rows))
    original = (tmp_path / sequences.REVIEWS).read_bytes()
    result = label.label(tmp_path, judge=False)
    assert [s["training_eligible"] for s in result["segments"]] == [False, True, False]
    queued, = json.loads((tmp_path / "clean/review_queue.json").read_text())
    assert queued == reviews["1"] | dict(cycle=1, demo_try=1, segment=0)
    assert (tmp_path / sequences.REVIEWS).read_bytes() == original


def test_delayed_review_uses_original_views_and_never_crosses_next_motion(tmp_path, monkeypatch):
    actions, segments, _, final = demo()
    frames, declarations = [], []
    for a in actions:
        data = a["data"]
        declarations.append(dict(call_id=data["call_id"], t_ns=a["started_ns"]-1,
                                 subgoal="lift", intent=data["intent"]))
        for cam in ("wrist", "stand"):
            for offset in (-10, 100, 510, 620):
                t = a["started_ns"] + offset*1_000_000
                name = f"{cam}-{t}"
                (tmp_path / name).write_bytes(name.encode())
                frames.append(dict(camera=cam, file=name, t_ns=t))
    for name, rows in [("intents", declarations), ("frames", frames), ("tools", actions), ("attempts", [final])]:
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))

    def judge(goal, before, after, **kwargs):
        if kwargs["intent"] == "move 2":
            raise TimeoutError("offline")
        return Verdict(kwargs["intent"] == "move 3", sequence_success=True)

    monkeypatch.setattr(sequences, "verify", judge)
    for a in reversed(actions):
        sequences.review(tmp_path, "task", a)
    reviews = sequences.load_reviews(tmp_path)
    assert reviews["1"]["before"]["wrist"] == "wrist-990000000"
    assert reviews["1"]["after"]["stand"] == "stand-1510000000"
    assert "offline" in reviews["2"]["verdict"]["error"]
    apply_live_verdicts(segments, actions, [final], reviews)
    assert [s["training_eligible"] for s in segments] == [False, False, True]
    assert [c.verdict["sequence_success"] for c in chunks(tmp_path, False)] == [True, None, True]
    declarations[1]["t_ns"] = 1_505_000_000
    (tmp_path / "intents.jsonl").write_text("".join(json.dumps(r)+"\n" for r in declarations))
    with pytest.raises(ValueError, match="frame pair"):
        sequences.sequence_views(tmp_path, actions[0])


def test_offline_processing_resumes_only_unfinished_reviews(tmp_path, monkeypatch):
    import numpy as np
    from autotune.learning.data import label

    actions, _, reviews, final = demo()
    (tmp_path / "clean").mkdir()
    np.savez(tmp_path / "clean/timeline.npz", t_ns=[a["started_ns"] for a in actions])
    monkeypatch.setattr(label, "clean", lambda run, *, recover_state=False: {})
    (tmp_path / "meta.json").write_text(json.dumps({"task": "task"}))
    (tmp_path / "frames.jsonl").touch()
    reviews["2"]["verdict"] = {"error": "timeout"}
    for name, rows in [("tools.jsonl", actions), ("attempts.jsonl", [final]),
                       (sequences.REVIEWS, [reviews["1"], reviews["2"]])]:
        (tmp_path / name).write_text("".join(json.dumps(row)+"\n" for row in rows))
    called = []

    def retry(run, task, action):
        key = action["data"]["call_id"]
        called.append(key)
        return dict(reviews[key], verdict=dict(success=key == "3", sequence_success=True))

    monkeypatch.setattr(label, "review", retry)
    assert not any(s["training_eligible"] for s in label.label(tmp_path, judge=False)["segments"])
    assert not called
    assert all(s["training_eligible"] for s in label.label(tmp_path)["segments"])
    assert called == ["2", "3"]


@pytest.mark.parametrize("legacy", [True, False])
def test_next_cycle_and_parking_do_not_wait_for_reviews(tmp_path, monkeypatch, legacy):
    from contextlib import asynccontextmanager
    from autotune.deploy.laptop import run_cycle
    from autotune.learning.data import label, video_export
    from autotune.policies.vla import controller as vla

    events = []
    parked = asyncio.Event()
    log = RunLog("task", ["astra"], ["stand", "wrist"], root=tmp_path)

    @asynccontextmanager
    async def session(*args, **kwargs):
        yield Session(None, None, log)
        events.append("released")

    async def park(*, slow=False):
        events.append("park")
        parked.set()
        return True

    @asynccontextmanager
    async def connect():
        yield SimpleNamespace(session=session, park=park, check=AsyncMock(return_value=[]))

    async def cycle(*args, astra, cycle, **kwargs):
        events.append(cycle)
        if cycle == 1:
            if legacy:
                astra.on_sequence({})
            else:
                assert astra.on_sequence is None
            return dict(cycle=1, outcome="demo_succeeded" if legacy else "demo_failed", demo={"started_ns": 1})
        return dict(cycle=2, outcome="task_done")

    async def review(self, action):
        await parked.wait()
        events.append("review")

    async def publish(log, summary):
        events.append("export")

    monkeypatch.setattr(run_cycle.Robot, "connect", connect)
    monkeypatch.setattr(vla, "VLAController", lambda **kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(sequences.SequenceReviews, "_run", review)
    monkeypatch.setattr(run_cycle, "run_cycle", cycle)
    def publish_video(run):
        assert run == log.dir
        events.append("video")
        return {1: "video-shard"}

    monkeypatch.setattr(video_export, "publish_video", publish_video)
    monkeypatch.setattr(run_cycle, "publish_demo", publish)
    monkeypatch.setattr(label, "label", lambda *a, **kw: events.append("label"))
    monkeypatch.setattr(log, "checkpoint", lambda: events.append("snapshot"))
    args = SimpleNamespace(task="task", dry_run=False, no_process=False, until_done=True,
                           max_cycles=2, no_park=False, subgoal=None)
    if legacy:
        args.video_review = False
    assert asyncio.run(asyncio.wait_for(run_cycle.main(args), 3)) == 0
    if legacy:
        assert events == [1, "snapshot", 2, "released", "park", "review", "export", "label"]
    else:
        assert events == [1, "snapshot", 2, "released", "park", "label", "video"]
        result = json.loads((log.dir / "outcome.json").read_text())
        assert result["cycles"][0]["shard"] == "video-shard"
        assert result["cycles"][0]["outcome"] == "demo_failed"
    log._tools.close()


def test_reviewed_stop_keeps_the_carry_separate_from_release():
    from autotune.learning.data.export import episode_groups

    actions, segments, reviews, final = lowering_demo()
    segments[1]["is_error"] = True
    reviews["2"]["verdict"]["sequence_success"] = False
    reviews["2"]["verdict"]["intent_checks"][1]["met"] = False
    actions[1]["data"]["result"]["steps"][0][0]["record"]["phase"]["completion"]["outcome"] = "stopped_short"
    apply_live_verdicts(segments, actions, [final], reviews)
    parts = [(s, [s["index"]], {}) for s in segments if s["training_eligible"]]
    groups = list(episode_groups(parts, [0, 1, 2], [0, 0, 0], {}))
    assert [[s["index"] for s, _, _ in g] for g in groups] == [[0], [2]]
    assert groups[1][0][2]["boundary"]["reason"] == "excluded sequence"


@pytest.mark.parametrize("issue", [None, "large", "stopped_short", "contact", "failed_final", "discontinuous"])
def test_partial_approach_requires_execution_alignment_and_continuity(issue, monkeypatch):
    from autotune.learning.data import export

    actions, segments, reviews, final = lowering_demo()
    segments[1]["is_error"] = True
    result = actions[1]["data"]["result"]
    result["phase"] = dict(state="stopped", failure=dict(stage="execution", detail="A motion was limited"))
    pose = dict(reason="stalled", position_shortfall_meters=.0008, orientation_shortfall_radians=.001)
    arm = result["steps"][0][0]["record"]
    arm.update(label="move_to_pose", command=dict(pose_limited=pose))
    verdict = reviews["2"]["verdict"]
    verdict["sequence_success"] = False
    verdict["intent_checks"][1].update(requirement="center jaws", met=False, kind="positioning")
    if issue == "large":
        pose["position_shortfall_meters"] = .02
    elif issue == "stopped_short":
        arm["phase"]["completion"]["outcome"] = "stopped_short"
    elif issue == "contact":
        verdict["intent_checks"][1].update(requirement="avoid contact", kind="physical")
    elif issue == "failed_final":
        final["verdict"]["success"] = False
    apply_live_verdicts(segments, actions, [final], reviews)
    monkeypatch.setattr(export, "check_pause", lambda *args: dict(joined=issue != "discontinuous", reason="gap"))
    parts = [(s, [s["index"]], {}) for s in segments if s["training_eligible"]]
    groups = export.episode_groups(parts, [0, 1, 2], [0, 1, 2], {})
    indices = [s["index"] for group in groups for s, _, _ in group]
    assert indices == ([] if issue == "failed_final" else [0, 1, 2] if issue is None else [0, 2])
    assert segments[1]["verdict"]["sequence_success"] is False


def test_physical_progress_can_start_a_demo_and_zero_ticks_do_not_block_it():
    actions, segments, reviews, final = lowering_demo()
    segments[0]["n_ticks"] = 0
    reviews["2"]["verdict"]["intent_checks"][1]["requirement"] = "Check alignment"
    reviews["2"]["trajectory_check"] = dict(kind="inspection", requirement="Check alignment",
                                            evidence="This asks for an internal decision.")
    apply_live_verdicts(segments, actions, [final], reviews)
    assert [s["training_eligible"] for s in segments] == [False, True, True]
    assert segments[1]["selection_reason"] == "physical checks passed"
    assert segments[1]["verdict"]["sequence_success"] is None
    reviews["2"]["trajectory_check"]["requirement"] = "unrelated"
    apply_live_verdicts(segments, actions, [final], reviews)
    assert not segments[1]["training_eligible"]


@pytest.mark.parametrize("issue", [None, "local", "missing", "unclear", "impact", "displacement", "lost_grip",
                                   "other_failure", "correction", "not_released", "fault", "final", "gap"])
def test_stopped_pose_needs_evidence_and_a_direct_verified_release(issue, monkeypatch):
    from autotune.learning.data import export

    actions, segments, reviews, final = lowering_demo()
    segments[1]["is_error"] = True
    result = actions[1]["data"]["result"]
    result["phase"]["state"] = "stopped"
    arm = result["steps"][0][0]["record"]
    arm["label"] = "move_to_pose"
    arm["phase"]["completion"]["outcome"] = "stopped_short"
    actions[2]["arguments"]["steps"] = [{"gripper_opening": 0.8}]
    release = dict(label="set_gripper", phase=dict(completion=dict(outcome="completed")))
    actions[2]["data"]["result"] = dict(phase=dict(state="completed"), steps=[[dict(record=release)]])
    verdict = reviews["2"]["verdict"]
    verdict["sequence_success"] = False
    verdict["intent_checks"][1].update(met=False, evidence="Lower than planned")
    note = dict(requirement="clear rim", object_secure=True, harmful_contact=False,
                unintended_displacement=False, evidence="Object held over the stationary bin")
    if issue == "local":
        reviews["2"]["trajectory_check"] = note
    elif issue != "missing":
        verdict["stop_review"] = note
    if issue == "unclear":
        note["harmful_contact"] = None
    elif issue == "impact":
        note["harmful_contact"] = True
    elif issue == "displacement":
        note["unintended_displacement"] = True
    elif issue == "lost_grip":
        note["object_secure"] = False
    elif issue == "other_failure":
        verdict["intent_checks"].append(dict(requirement="avoid impact", met=False, evidence="hit bin"))
    elif issue == "correction":
        release["label"] = "move_to_pose"
    elif issue == "not_released":
        reviews["3"]["verdict"]["success"] = False
    elif issue == "fault":
        arm["phase"]["completion"]["outcome"] = "fault"
    elif issue == "final":
        final["verdict"]["success"] = False
    apply_live_verdicts(segments, actions, [final], reviews)
    monkeypatch.setattr(export, "check_pause", lambda *args: dict(joined=issue != "gap", reason="gap"))
    parts = [(s, [s["index"]], {}) for s in segments if s["training_eligible"]]
    groups = export.episode_groups(parts, [0, 1, 2], [0, 1, 2], {})
    included = [s["index"] for group in groups for s, _, _ in group]
    assert (1 in included) == (issue in (None, "local"))
    assert verdict["sequence_success"] is False
    if 1 in included:
        assert segments[1]["included_by_context"] and not segments[1]["needs_review"]
        assert segments[1]["trajectory_check"] == note
    if issue == "missing":
        assert segments[1]["needs_review"]


def approach_demo():
    """Two disputed approaches, then an independently verified grasp."""
    actions, segments, reviews, final = demo()
    del reviews["1"]["verdict"]["object_progress"]
    for i, seg in enumerate(segments):
        seg.update(n_ticks=1, ticks=[i, i])
    for i in (0, 1):
        move = actions[i]
        move["arguments"]["steps"] = [{}]
        phase = dict(state="completed")
        command = {}
        if i == 0:
            segments[i]["is_error"] = True
            phase = dict(state="stopped", failure=dict(stage="execution", detail="A motion was limited"))
            command["pose_limited"] = dict(reason="stalled", position_shortfall_meters=.00152,
                                           orientation_shortfall_radians=.002)
        pose = dict(label="move_to_pose", command=command, phase=dict(completion=dict(outcome="completed")))
        move["data"]["result"] = dict(phase=phase, steps=[[dict(record=pose)]])
        reviews[str(i+1)]["verdict"].update(
            sequence_success=False, intent_checks=[
                dict(kind="physical", requirement="Stay open", met=True, evidence="Jaws apart"),
                dict(kind="positioning", requirement="Center", met=False, evidence="Offset")],
            approach_review=dict(kind="approach", harmful_contact=False, unintended_displacement=False,
                                 evidence="Open jaws moved closer. Block stayed still."))
    return actions, segments, reviews, final


@pytest.mark.parametrize("issue,expected", [
    (None, [0, 1, 2]), ("adjustment", [1, 2]), ("retreat", [1, 2]), ("contact", [2]),
    ("unclear", [2]), ("disturbed", [2]), ("missing", [2]), ("failed grasp", [2]),
    ("physical", [2]), ("stopped", [2]), ("empty", [2]), ("failed demo", []),
    ("gap before descent", [1, 2]), ("gap before close", [2]), ("legacy", [0, 1, 2]),
])
def test_backward_review_requires_verified_continuous_approach(issue, expected, monkeypatch):
    from autotune.learning.data import export

    actions, segments, reviews, final = approach_demo()
    first = reviews["1"]["verdict"]
    second = reviews["2"]["verdict"]
    check = second["approach_review"]
    pose = actions[1]["data"]["result"]["steps"][0][0]["record"]
    if issue == "adjustment":
        actions[0]["data"]["result"]["steps"][0][0]["record"]["command"]["pose_limited"][
            "position_shortfall_meters"] = .0021
    elif issue == "retreat":
        first["approach_review"]["kind"] = "retreat"
        first["sequence_success"] = True
    elif issue == "contact":
        check["harmful_contact"] = True
    elif issue == "unclear":
        check["harmful_contact"] = None
    elif issue == "disturbed":
        check["unintended_displacement"] = True
    elif issue == "missing":
        del reviews["2"]
    elif issue == "failed grasp":
        pose["label"] = "set_gripper"
    elif issue == "physical":
        second["intent_checks"][1]["kind"] = "physical"
    elif issue == "stopped":
        pose["phase"]["completion"]["outcome"] = "stopped_short"
    elif issue == "empty":
        segments[1]["n_ticks"] = 0
    elif issue == "failed demo":
        final["verdict"]["success"] = False
    elif issue == "legacy":
        del second["intent_checks"][1]["kind"]
        reviews["2"]["trajectory_check"] = dict(positioning_requirements=["Center"],
                                                  approach_review=second.pop("approach_review"))
    apply_live_verdicts(segments, actions, [final], reviews)
    gap = {"gap before descent": 1, "gap before close": 2}.get(issue)
    monkeypatch.setattr(export, "check_pause", lambda feedback, a, b: dict(joined=b != gap, reason="gap"))
    parts = [(s, [s["index"]], {}) for s in segments if s["training_eligible"]]
    groups = list(export.episode_groups(parts, [0, 1, 2], [0, 1, 2], {}))
    assert [[s["index"] for s, _, _ in group] for group in groups] == ([expected] if expected else [])
    if 1 in expected:
        assert segments[1]["verdict"]["sequence_success"] is False
        assert segments[1]["confirmed_by"] == 2
        assert segments[1]["selection_reason"] == "approach confirmed by outcome"


@pytest.mark.parametrize("issue", [
    None, "local", "substantial", "unknown", "harm", "realign", "uncertain intent", "failed check",
    "missing evidence", "conflict", "no grasp", "later grasp", "feedback gap", "failed demo",
])
def test_minor_shift_needs_immediate_verified_grasp(issue, monkeypatch):
    from autotune.learning.data import export

    actions, segments, reviews, final = approach_demo()
    # A clean descent, an insertion with slight displacement, then a secure grasp.
    for i in ("1", "2"):
        verdict = reviews[i]["verdict"]
        verdict["sequence_success"] = True
        verdict["intent_checks"] = [dict(kind="physical", requirement="Reach rim", met=True,
                                          evidence="Finger at rim")]
    actions[0]["data"]["result"]["steps"][0][0]["record"]["command"]["pose_limited"][
        "position_shortfall_meters"] = .0006
    shift = reviews["2"]["verdict"]["approach_review"]
    shift.update(unintended_displacement=True, evidence="Roll nudged slightly. Finger inside rim.")
    extra = dict(minor_target_shift=True, still_graspable=True)
    if issue in ("local", "conflict"):
        reviews["2"]["trajectory_check"] = dict(**extra, evidence="Only the roll moved. Ready to close.")
    else:
        shift.update(extra)
    reviews["3"]["verdict"]["object_progress"] = dict(kind="grasped", evidence="Jaws clamp the rim.")
    if issue in ("substantial", "conflict"):
        shift["minor_target_shift"] = False
    elif issue == "unknown":
        shift["minor_target_shift"] = None
    elif issue == "harm":
        shift["harmful_contact"] = True
    elif issue == "realign":
        shift["still_graspable"] = False
    elif issue == "uncertain intent":
        reviews["2"]["verdict"]["sequence_success"] = None
    elif issue == "failed check":
        reviews["2"]["verdict"]["intent_checks"][0]["met"] = False
    elif issue == "missing evidence":
        shift["evidence"] = " "
    elif issue == "no grasp":
        reviews["3"]["verdict"]["object_progress"]["kind"] = "lifted"
    elif issue == "later grasp":
        first = reviews["1"]["verdict"]
        first["approach_review"], reviews["2"]["verdict"]["approach_review"] = shift, first["approach_review"]
    elif issue == "failed demo":
        final["verdict"]["success"] = False
    apply_live_verdicts(segments, actions, [final], reviews)
    monkeypatch.setattr(export, "check_pause", lambda _, a, b: dict(
        joined=not (issue == "feedback gap" and b == 2), reason="gap"))
    parts = [(s, [s["index"]], {}) for s in segments if s["training_eligible"]]
    groups = export.episode_groups(parts, [0, 1, 2], [0, 1, 2], {})
    included = [[s["index"] for s, _, _ in group] for group in groups]
    if issue in (None, "local"):
        assert included == [[0, 1, 2]]
        assert segments[1]["confirmed_by"] == 2
        assert segments[1]["selection_reason"] == "minor shift confirmed by grasp"
        assert segments[1]["trajectory_check"]["minor_target_shift"] is True
        assert "training_exclusion" not in segments[1]
        assert shift["unintended_displacement"] is True
    elif issue == "later grasp":
        assert included == [[1, 2]]
    else:
        assert included == ([] if issue == "failed demo" else [[2]])


def test_confirmation_requires_the_end_of_the_reviewed_motion(monkeypatch):
    from autotune.learning.data import export

    actions, segments, reviews, final = approach_demo()
    segments[2]["ticks"] = [2, 3]
    apply_live_verdicts(segments, actions, [final], reviews)
    monkeypatch.setattr(export, "check_pause", lambda *args: dict(joined=True))
    parts = [(s, [s["index"]], {}) for s in segments] + [(segments[2], [3], {})]
    groups = export.episode_groups(parts, [0, 1, 2, 3], [0, 1, 2, 2], {})
    assert [[s["index"] for s, _, _ in group] for group in groups] == [[2]]
