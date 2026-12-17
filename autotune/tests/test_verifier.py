import json
import types

import numpy as np

from autotune.judging import verifier
from autotune.judging.verifier import parse_verdict, verify


def test_only_real_booleans_count():
    assert parse_verdict('{"success": true, "evidence": "held"}').success is True
    assert parse_verdict('{"success": false}').success is False
    for text in ('{"success": "false"}', '{"success": "true"}', '{"success": 1}', '{}'):
        verdict = parse_verdict(text)
        assert verdict.success is None and verdict.error


def test_unparseable_verdicts_are_unknown():
    assert parse_verdict("not json").success is None
    assert parse_verdict("[true]").success is None


def test_task_completion_requires_explicit_boolean_and_evidence(monkeypatch):
    prompts = []
    answer = dict(success=False, task_done=True, task_evidence="The tape rests on the plate, jaws clear.")

    def create(**kwargs):
        prompts.append(kwargs["input"][0]["content"][0]["text"])
        return types.SimpleNamespace(output_text=json.dumps(answer))

    client = types.SimpleNamespace(responses=types.SimpleNamespace(create=create))
    monkeypatch.setattr(verifier, "_client", lambda: client)
    views = {"stand": b"stand", "wrist": b"wrist"}
    verdict = verify("move the open gripper above the tape", views, views, task="Put the tape on the plate")
    assert len(prompts) == 1 and "task_done" in prompts[0] and "released" in prompts[0]
    assert verdict.success is False and verdict.task_done is True
    assert verdict.task_evidence == answer["task_evidence"]
    for invalid in ({"task_done": "true"}, {"task_done": 1}, {"task_done": None},
                    {"task_evidence": " "}, {"task_evidence": None}):
        assert parse_verdict(json.dumps(answer | invalid)).task_done is None


def test_physical_checks_reach_the_prompt_and_client_errors_are_unknown(monkeypatch):
    sent = {}

    class Responses:
        def create(self, **kwargs):
            sent["prompt"] = kwargs["input"][0]["content"][0]["text"]
            return types.SimpleNamespace(output_text='{"success": true, "evidence": "e", "scene_effect": "none"}')

    monkeypatch.setattr(verifier, "_client", lambda: types.SimpleNamespace(responses=Responses()))
    image = np.zeros((4, 4, 3), np.uint8)
    verdict = verify("grasp the block", {"stand": image}, {"stand": image},
                     checks=[lambda before, after, result: "gripper stopped at 0.95 rad", lambda *a: None])
    assert verdict.success is True
    assert "  - gripper stopped at 0.95 rad" in sent["prompt"] and "Measurements" in sent["prompt"]

    class Broken:
        def create(self, **kwargs):
            raise ConnectionError("offline")

    monkeypatch.setattr(verifier, "_client", lambda: types.SimpleNamespace(responses=Broken()))
    verdict = verify("grasp the block", {"stand": image}, {"stand": image})
    assert verdict.success is None and "ConnectionError" in verdict.error


def test_one_verification_separates_progress_from_completion(monkeypatch):
    prompts = []

    def create(**kwargs):
        prompts.append(kwargs["input"][0]["content"][0]["text"])
        return types.SimpleNamespace(output_text='{"success":false,"sequence_success":true,'
                                                 '"intent_checks":[{"requirement":"center","met":true,'
                                                 '"evidence":"The block lies between the jaws."}],'
                                                 '"sequence_evidence":"Both jaws are centered.",'
                                                 '"object_progress":null}')

    client = types.SimpleNamespace(responses=types.SimpleNamespace(create=create))
    monkeypatch.setattr(verifier, "_client", lambda: client)
    frames = {"stand": b"jpeg", "wrist": b"jpeg"}
    result = verify("grasp the block", frames, frames, intent="Center the open jaws")
    assert len(prompts) == 1 and "Center the open jaws" in prompts[0] and "grasp the block" in prompts[0]
    assert result.sequence_success is True and result.success is False
    assert "Never award partial credit" in prompts[0]
    assert result.intent_checks[0]["met"] is True
    assert "object_progress" in prompts[0] and result.object_progress is None
    assert "approach_review" in prompts[0] and result.approach_review is None
    assert "minor_target_shift" in prompts[0] and "still_graspable" in prompts[0]
    assessment = dict(kind="approach", harmful_contact=False, unintended_displacement=False,
                      evidence="The fingers descend alongside the stationary block.")
    assert parse_verdict(json.dumps(dict(success=False, approach_review=assessment))).approach_review == assessment
    progress = dict(kind="lifted", evidence="The held block is now visibly above the table.")
    assert parse_verdict(json.dumps(dict(success=False, object_progress=progress))).object_progress == progress
    assert result.sequence_evidence == "Both jaws are centered."
    for value in ('"true"', '1', 'null'):
        verdict = parse_verdict('{"success":true,"sequence_success":' + value + '}')
        assert verdict.success is True and verdict.sequence_success is None


def test_partial_alignment_overrides_positive_summary_even_with_uncertain_motion():
    checks = [
        dict(requirement="lift", met=True, evidence="Reported lift completed"),
        dict(requirement="avoid touching", met=None, evidence="No intermediate view"),
        dict(requirement="center the gap", met=False, evidence="Closer but still offset"),
    ]
    raw = dict(success=False, sequence_success=True, intent_checks=checks)
    verdict = parse_verdict(json.dumps(raw), require_intent=True)
    assert verdict.sequence_success is False and verdict.success is False
    assert "Closer but still offset" in verdict.sequence_evidence
    assert verdict.to_dict()["intent_checks"] == checks


def test_missing_or_uncertain_evidence_cannot_pass_even_when_subgoal_succeeds():
    check = dict(requirement="lift", met=True, evidence="Visible clearance")
    for checks in (None, [], [check, None], [dict(check, met=None)], [dict(check, met=1)],
                   [dict(check, met="true")], [dict(check, evidence=" ")]):
        raw = json.dumps(dict(success=True, sequence_success=True, intent_checks=checks))
        result = parse_verdict(raw, require_intent=True)
        assert result.sequence_success is None and result.success is True
    assert parse_verdict('{"success":true,"sequence_success":true}', require_intent=True).sequence_success is None
