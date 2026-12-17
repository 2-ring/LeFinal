"""Offline recovery must retain evidence and exclude the unsuccessful tail."""
import numpy as np
import pytest

from autotune.learning.data.clean import MissingRecording, state_joints
from autotune.learning.data.label import apply_live_verdicts
from autotune.tests.demo_fixture import demo


def test_state_recovery_preserves_measured_and_commanded_samples():
    state = [dict(t_ns=i*100_000_000, arm="arm", measured_joints=[i]*5, commanded_joints=[i+1]*5)
             for i in range(5)]
    t, measured, commanded = state_joints(state)
    assert t.tolist() == [s["t_ns"] for s in state]
    np.testing.assert_array_equal(measured + 1, commanded)
    for change in [dict(t_ns=0), dict(t_ns=700_000_000), dict(arm="second"), dict(fault="error"),
                   dict(trip="trip"), dict(commanded_joints=None), dict(measured_joints=[np.nan]*5)]:
        with pytest.raises(MissingRecording):
            state_joints([*state[:-1], state[-1] | change])


def recorded_actions(kinds):
    actions, segments, reviews, final = demo()
    for i, kind in enumerate(kinds):
        segments[i].update(n_ticks=10, ticks=[i*10, i*10+9])
        actions[i]["arguments"]["steps"] = [{}]
        label = "set_gripper" if kind in ("grasped", "release") else "move_to_pose"
        pose = dict(label=label, command={}, phase=dict(completion=dict(outcome="completed")))
        actions[i]["data"]["result"] = dict(phase=dict(state="completed"), steps=[[dict(record=pose)]])
        v = reviews[str(i+1)]["verdict"]
        v.update(intent_checks=[dict(met=True, requirement="move", evidence="observed")],
                 object_progress=dict(kind=kind, evidence="observed progress"),
                 approach_review=dict(kind="other", harmful_contact=False, unintended_displacement=False,
                                      evidence="target secure"))
    return actions, segments, reviews, final


@pytest.mark.parametrize("issue", [None, "offline", "impact", "unknown", "slip", "lost", "no lift"])
def test_settling_requires_immediate_clean_lift(issue):
    actions, segments, reviews, final = recorded_actions(["hover", "grasped", "lifted"])
    reviews["1"]["verdict"]["sequence_success"] = False
    scene = reviews["2"]["verdict"]["approach_review"]
    scene.update(unintended_displacement=True, closure_settling=True)
    if issue == "offline":
        scene.pop("closure_settling")
        reviews["2"]["trajectory_check"] = dict(closure_settling=True, evidence="settled between jaws")
    elif issue == "impact":
        scene["harmful_contact"] = True
    elif issue == "unknown":
        scene["closure_settling"] = None
    elif issue == "slip":
        reviews["3"]["verdict"]["approach_review"]["unintended_displacement"] = True
    elif issue == "lost":
        final["verdict"]["success"] = False
    elif issue == "no lift":
        reviews["3"]["verdict"].pop("object_progress")
    apply_live_verdicts(segments, actions, [final], reviews)
    assert segments[1]["training_eligible"] == (issue in (None, "offline"))
    if segments[1]["training_eligible"]:
        assert segments[1]["confirmed_by"] == 2 and scene["unintended_displacement"]


@pytest.mark.parametrize("issue", [None, "missing", "stale", "stopped", "impact", "uncertain", "no transport"])
def test_explicit_transport_cut_never_includes_failed_release(issue):
    actions, segments, reviews, final = recorded_actions(["lifted", "moved_toward_target", "release"])
    reviews["3"]["verdict"].update(sequence_success=False, success=False)
    if issue != "missing":
        reviews["2"]["trajectory_check"] = dict(transport_cut=True, evidence="held over bin")
    if issue == "stale":
        reviews["2"]["started_ns"] += 1
    elif issue == "stopped":
        segments[1]["is_error"] = True
    elif issue == "impact":
        reviews["2"]["verdict"]["approach_review"]["harmful_contact"] = True
    elif issue == "uncertain":
        reviews["3"]["verdict"]["sequence_success"] = None
    elif issue == "no transport":
        reviews["2"]["verdict"].pop("object_progress")
    apply_live_verdicts(segments, actions, [final], reviews)
    assert [s["index"] for s in segments if s["training_eligible"]] == ([] if issue else [0, 1])
