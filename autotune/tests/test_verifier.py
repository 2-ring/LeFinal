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
