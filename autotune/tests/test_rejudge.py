import json

import pytest

from autotune.judging import rejudge
from autotune.judging.verifier import Verdict
from autotune.learning.data.astra_replay import NS, apply_reevaluation, chunks


def test_rejudge_uses_predeclared_intent_and_settled_views_without_old_labels(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "example"
    run.mkdir(parents=True)
    intent = "Center the gap over the roll."
    attempt = dict(phase="demo", controller="astra", cycle=1, demo_try=4, started_ns=NS,
                   finished_ns=4*NS, t_ns=6*NS, goal="hover", report="completed",
                   details=dict(intent=intent), verdict=dict(sequence_success=True, success=False,
                                                            sequence_evidence="old explanation"))
    action = dict(name="action_sequence", controller="astra", started_ns=2*NS,
                  finished_ns=4*NS, data=dict(intent=intent))
    (run / "meta.json").write_text(json.dumps(dict(task="pick up tape")))
    frames = []
    for camera in ["stand", "wrist"]:
        for ms in [950, 1100, 4100, 4350, 5100]:
            name = f"{camera}-{ms}"
            (run / name).write_bytes(name.encode())
            frames.append(dict(camera=camera, t_ns=ms * 1_000_000, file=name))
    for name, rows in [("attempts", [attempt]), ("tools", [action]), ("frames", frames)]:
        (run / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def judge(goal, before, after, **kwargs):
        assert goal == "hover"
        assert before == {"stand": b"stand-950", "wrist": b"wrist-950"}
        assert after == {"stand": b"stand-4350", "wrist": b"wrist-4350"}
        assert kwargs == dict(intent=intent, robot_result="completed", task="pick up tape")
        return Verdict(False, sequence_success=False, sequence_evidence="offset")

    monkeypatch.setattr(rejudge, "verify", judge)
    output = tmp_path / "recheck.jsonl"
    rejudge.evaluate(run, output)
    clips = chunks(run, full=False)
    apply_reevaluation(run, clips, output)
    assert clips[0].verdict["sequence_success"] is False
    assert clips[0].attempt["verdict"] == attempt["verdict"]
    with pytest.raises(FileExistsError):
        rejudge.evaluate(run, output)
    with pytest.raises(ValueError, match="does not match"):
        apply_reevaluation(tmp_path / "other", clips, output)
