import json

from autotune.learning.data.astra_replay import NS, chunks


def test_replay_keeps_failures_and_distinguishes_chunk_from_subgoal(tmp_path):
    run = tmp_path / "runs" / "example"
    run.mkdir(parents=True)
    attempts, actions = [], []
    for i, controller in enumerate(["vla", "astra", "astra", "reset"]):
        t = i * 10 * NS
        actions.append(dict(controller=controller, name="action_sequence", started_ns=t + 3 * NS,
                            finished_ns=t + 6 * NS))
        attempts.append(dict(controller=controller, phase="demo", cycle=1, demo_try=i,
                             started_ns=t, finished_ns=t + 7 * NS, t_ns=t + 9 * NS,
                             verdict=dict(success=False, sequence_success=i == 2)))
    for name, rows in [("attempts", attempts), ("tools", actions)]:
        (run / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    shard = tmp_path / "shards" / "example-cycle001"
    shard.mkdir(parents=True)
    (shard / "manifest.json").write_text(json.dumps({"segments": [{"run": "example", "demo_try": 2}]}))

    one, two = chunks(run, full=False)
    assert one.verdict["sequence_success"] is False and one.exported == "NO"
    assert two.verdict == {"success": False, "sequence_success": True} and two.exported == "YES"
    assert (one.start, one.end) == (12 * NS + NS // 2, 18 * NS)
    assert [one.phase(t * NS) for t in (12, 15, 17)] == ["BEFORE", "ACTION", "AFTER"]
    assert [(c.start, c.end) for c in chunks(run, full=True)] == [(10 * NS, 19 * NS), (20 * NS, 29 * NS)]


def test_unmatched_action_is_unrated(tmp_path):
    (tmp_path / "attempts.jsonl").write_text("")
    (tmp_path / "tools.jsonl").write_text(json.dumps(dict(
        controller="astra", name="action_sequence", started_ns=NS, finished_ns=2 * NS)))
    clip, = chunks(tmp_path, full=False)
    assert clip.verdict == {} and clip.exported == "UNKNOWN"
