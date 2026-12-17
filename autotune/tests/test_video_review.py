"""Video recommendations select ticks without relabelling or exporting."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from autotune.judging import video_review as vr


def answer(*ranges):
    return dict(summary="Contact seen", completed_by_robot=False, ranges=list(ranges))


def span(a, b):
    return dict(start=a, end=b, evidence="Visible grasp")


def test_ranges_are_inclusive_and_cannot_change_goals():
    blocks = [dict(start=2, end=6, segment=3, call_id="a"), dict(start=7, end=8, segment=4, call_id="b")]
    assert vr.validate(answer(), blocks) == []
    assert vr.validate(answer(span(3, 5)), blocks) == [dict(span(3, 5), segment=3, call_id="a")]
    for bad in [answer(span(3, 4) | dict(goal="replacement")), answer() | dict(prompt="replacement"),
                answer(span(2, 4), span(4, 6)), answer(span(1, 2)), answer(span(6, 7)), answer(span(4, 3)),
                answer(span(2.0, 5)), answer(span(7, 8), span(2, 5)), answer(span(3, 4) | dict(evidence=""))]:
        with pytest.raises(ValueError):
            vr.validate(bad, blocks)


def test_grouping_never_bridges_discarded_ticks_or_missing_feedback():
    blocks = [dict(start=0, end=2, segment=1, call_id="a"), dict(start=3, end=5, segment=2, call_id="b"),
              dict(start=6, end=7, segment=2, call_id="b"), dict(start=8, end=9, segment=3, call_id="c")]
    times = np.arange(10) * 33_333_333
    times[6:] += 1_000_000_000
    t = np.arange(16)*100_000_000
    feedback = dict(joint_ns=t, gripper_ns=t, joints=np.zeros((16, 5)), gripper=np.zeros(16))
    selected = vr.validate(answer(span(0, 2), span(3, 5), span(6, 7), span(8, 9)), blocks)
    assert vr.group_ranges(blocks, selected, times, feedback) == [selected[:2], selected[2:]]
    assert len(vr.group_ranges(blocks, selected, times, {})) == 4
    selected = vr.validate(answer(span(0, 1), span(3, 5), span(8, 9)), blocks)
    assert len(vr.group_ranges(blocks, selected, times, feedback)) == 3


def test_review_uses_all_motion_pairs_and_pause_context(tmp_path, monkeypatch):
    goal = "grasp the purple block"
    demo = dict(goal=goal, cycle=2, started_ns=0, finished_ns=800_000_000)
    seg = dict(index=0, controller="astra", subgoal=goal, cycle=2, call_id="abc",
               start_ns=100_000_000, end_ns=205_000_000, training_eligible=False)
    intent = dict(t_ns=1, intent="pinch", subgoal=goal, call_id="abc")
    action = dict(controller="astra", subgoal=goal, name="action_sequence", text="completed",
                  started_ns=seg["start_ns"], finished_ns=seg["end_ns"],
                  data=dict(intent="pinch", corrective_demo=True, call_id="abc", demo_started_ns=0))
    times = np.arange(4)*33_333_333+100_000_000
    assigned = np.zeros(4, int)
    blocks = vr.blocks_for(demo, [seg], [action], {"abc": intent}, times, assigned)
    with pytest.raises(ValueError):
        vr.blocks_for(demo, [seg], [action], {"abc": intent | dict(subgoal="changed")}, times, assigned)
    z, cameras = dict(t_ns=times), {}
    for cam in vr.CAMERAS:
        folder = tmp_path / "frames" / cam
        folder.mkdir(parents=True)
        paths = [folder / f"{i}.jpg" for i in range(4)]
        for i, path in enumerate(paths):
            cv2.imwrite(str(path), np.full((12, 16, 3), 50*i, np.uint8))
        z["frame_" + cam] = [str(paths[i].relative_to(tmp_path)) for i in [0, 1, 1, 2]]
        cameras[cam] = [(i*100_000_000, str(paths[3].relative_to(tmp_path))) for i in range(9)]
    tiles = list(vr.tiles(demo, blocks, z, cameras))
    assert [tag for _, tag, _ in tiles] == ["CTX", "F0", "F1-2", "F3", "CTX", "CTX"]
    gaps = list(vr.tiles(demo, blocks, z, cameras | {"wrist": []}))
    assert all(paths[1] is None for _, tag, paths in gaps if tag == "CTX")
    assert [t for t in gaps if t[1] != "CTX"] == [t for t in tiles if t[1] != "CTX"]
    assert len(list(vr.sheets(tmp_path, demo, gaps))) == 1
    with pytest.raises(ValueError, match="Unexpected wrist image"):
        list(vr.sheets(tmp_path, demo, [(0, "F0", [gaps[0][2][0], "invalid.jpg"])]))
    missing = [gaps[0][2][0], "frames/wrist/absent.jpg"]
    assert len(list(vr.sheets(tmp_path, demo, [(0, "CTX", missing)]))) == 1
    with pytest.raises(ValueError, match="Unreadable camera frame"):
        list(vr.sheets(tmp_path, demo, [(0, "F0", missing)]))
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(model="astra", id="response", usage=None,
                               output_text=json.dumps(answer(span(1, 3))))

    monkeypatch.setattr(vr, "_client", lambda: SimpleNamespace(responses=SimpleNamespace(create=create)))
    for _ in range(2):
        decision = vr.ask(tmp_path, demo, blocks, z, cameras, tmp_path, "astra")
        assert decision["goal"] == goal and decision["selected"][0]["start"] == 1
    assert len(calls) == 1 and calls[0]["store"] is False
    prompt = calls[0]["input"][0]["content"][0]["text"]
    assert goal in prompt and "training_eligible" not in prompt
    with pytest.raises(FileNotFoundError):
        vr.ask(tmp_path, demo, blocks, z, cameras, tmp_path, "other-model", cached_only=True)
    assert len(calls) == 1


def test_exact_video_export_preserves_partial_clips_and_recorded_goal(tmp_path):
    from autotune.learning.data.video_export import video_groups

    seg = dict(index=0, cycle=1, controller="astra", call_id="a", subgoal="place tape", intent="carry",
               demo_try=1, robot_result="stopped", start_ns=0, end_ns=300_000_000, training_eligible=False)
    blocks = [dict(segment=0, call_id="a", start=0, end=7)]
    selected = vr.validate(answer(span(1, 3), span(5, 6)), blocks)
    clips = [dict(ranges=[r], frames=r["end"] - r["start"] + 1) for r in selected]
    decision = dict(cycle=1, goal=seg["subgoal"], blocks=blocks, selected=selected,
                    completed_by_robot=False, clips=clips)
    assigned = np.zeros(8, int)
    z = dict(t_ns=np.arange(8)*33_333_333, state_joints=np.zeros((8, 5)), action_joints=np.zeros((8, 5)),
             state_gripper=np.zeros(8), action_gripper=np.zeros(8))

    def groups():
        return list(video_groups(tmp_path, [decision], [seg], assigned, z, {}))

    result = groups()
    assert [g[0][1].tolist() for g in result] == [[1, 2, 3], [5, 6]]
    assert all(g[0][2]["subgoal"] == "place tape" and g[0][2]["success"] is False for g in result)
    decision["goal"] = "release tape"
    with pytest.raises(ValueError):
        groups()
    decision["goal"] = seg["subgoal"]
    assigned[3] = 1
    with pytest.raises(ValueError):
        groups()
    assigned[3] = 0
    clips[0]["ranges"] = selected
    with pytest.raises(ValueError):
        groups()


def test_publish_video_archives_superseded_shards_and_handles_abstention(tmp_path, monkeypatch):
    from autotune.learning.data import export, video_export

    root = tmp_path / "shards"
    run = tmp_path / "run"
    dest = root / "run-cycle001"
    dest.mkdir(parents=True)
    old = dict(source_runs=["run"], created="old")
    (dest / "manifest.json").write_text(json.dumps(old))
    demo = dict(cycle=1, clips=[{}])
    def review(run, *, cached_only, on_decision):
        if not cached_only:
            on_decision(demo)
        return dict(demonstrations=[demo])

    monkeypatch.setattr(video_export, "review", review)

    def build(runs, name, *, output_dir, video_reviews):
        assert video_reviews == {"run": [demo]}
        path = output_dir / name
        path.mkdir()
        (path / "manifest.json").write_text(json.dumps(old | dict(selection="astra_video")))
        return path

    monkeypatch.setattr(export, "export", build)
    with pytest.raises(FileExistsError):
        video_export.publish_video(run, root=root)
    assert json.loads((dest / "manifest.json").read_text()) == old
    assert video_export.publish_video(run, root=root, replace=True) == {1: dest.name}
    assert video_export.publish_video(run, root=root) == {1: dest.name}
    backups = list((tmp_path / "archive").glob("*/*/manifest.json"))
    assert len(backups) == 1 and json.loads(backups[0].read_text()) == old
    demo["clips"] = []
    assert video_export.publish_video(run, root=root, replace=True) == {}
    assert not dest.exists()


def test_publication_survives_failed_reviews_and_exports(tmp_path, monkeypatch):
    from autotune.learning.data import video_export

    run = tmp_path / "runs" / "demo"
    clean = run / "clean"
    clean.mkdir(parents=True)
    (run / "outcome.json").write_text("{}")
    (clean / "segments.json").write_text(json.dumps(dict(clean=dict(fps=30), segments=[])))
    np.savez(clean / "timeline.npz", t_ns=np.arange(2))
    np.save(clean / "segment_of_tick.npy", np.zeros(2))
    np.savez(clean / "feedback.npz")
    for name in ("frames", "tools"):
        (run / f"{name}.jsonl").write_text("")
    attempts = [dict(controller="astra", phase="demo", cycle=i) for i in range(1, 5)]
    (run / "attempts.jsonl").write_text("\n".join(map(json.dumps, attempts)))
    published = []

    def ask(run, demo, *args, **kwargs):
        if demo["cycle"] == 2:
            assert published == [1]
            raise ValueError("review failed")
        return dict(cycle=demo["cycle"], selected=[])

    def publish(run, decision, **kwargs):
        if decision["cycle"] == 3:
            raise OSError("export failed")
        published.append(decision["cycle"])
        return str(decision["cycle"])

    monkeypatch.setattr(vr, "blocks_for", lambda *args: [{}])
    monkeypatch.setattr(vr, "ask", ask)
    monkeypatch.setattr(vr, "group_ranges", lambda *args: [])
    monkeypatch.setattr(video_export, "publish_cycle", publish)
    with pytest.raises(RuntimeError, match="review failed.*export failed"):
        video_export.publish_video(run, root=tmp_path / "shards")
    assert published == [1, 4]
    report = json.loads((tmp_path / "previews/demo/astra-video/review.json").read_text())
    assert set(report["failures"]) == {"2", "3"}
