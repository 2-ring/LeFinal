"""Publish full-video Astra selections as one Molmo shard per reviewed cycle."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from autotune.judging.video_review import FPS, group_ranges, review
from autotune.learning.data.clean import load_jsonl
from autotune.paths import SHARDS


def use_video_review(runs, controllers, enabled):
    """Recognize continuous hybrid demonstrations, including ones with missing declarations."""
    if not enabled or controllers != ("astra",):
        return False
    hybrid = [(r / "attempts.jsonl").exists() and any(
        row.get("phase") == "demo" and "demo_started_ns" in (row.get("details") or {})
        for row in load_jsonl(r / "attempts.jsonl")) for r in runs]
    if any(hybrid) and not all(hybrid):
        raise ValueError("Export hybrid demonstrations separately from older recordings")
    return any(hybrid)


def video_groups(run, decisions, segments, assigned, z, feedback):
    """Use reviewed cuts verbatim, without the legacy sequence eligibility filter."""
    times = z["t_ns"]
    previous = -1
    for decision in decisions:
        groups = group_ranges(decision["blocks"], decision["selected"], times, feedback)
        if groups != [c["ranges"] for c in decision["clips"]]:
            raise ValueError("Video clip boundaries have changed")
        for clip, ranges in zip(decision["clips"], groups):
            group = []
            for part, item in enumerate(ranges):
                a, b, i = item["start"], item["end"], item["segment"]
                if not previous < a <= b < len(times) or not 0 <= i < len(segments):
                    raise ValueError("Invalid video range")
                previous = b
                seg = segments[i]
                if (seg["index"] != i or seg["controller"] != "astra" or seg["cycle"] != decision["cycle"]
                        or seg["subgoal"] != decision["goal"] or seg["call_id"] != item["call_id"]
                        or not seg["start_ns"] <= times[a] <= times[b] <= seg["end_ns"]
                        or not np.all(assigned[a:b+1] == i) or np.any(np.diff(times[a:b+1]) > 1.5e9 / FPS)):
                    raise ValueError(f"Video selection no longer matches segment {i}")
                ticks = np.arange(a, b+1)
                for key in ("state_joints", "state_gripper", "action_joints", "action_gripper"):
                    if not np.isfinite(z[key][ticks]).all():
                        raise ValueError(f"Invalid {key} at segment {i}")
                info = dict(run=run.name, segment=i, part=part, controller="astra", subgoal=seg["subgoal"],
                            call_id=seg["call_id"], intent=seg["intent"], demo_try=seg["demo_try"],
                            robot_result=seg["robot_result"], frames=len(ticks), tick_start=a, tick_end=b,
                            selection_reason="full-video Astra review", video_evidence=item["evidence"],
                            success=decision["completed_by_robot"])
                group.append((seg, ticks, info))
            if sum(len(ticks) for _, ticks, _ in group) != clip["frames"]:
                raise ValueError("Video clip frame count changed")
            yield group


def publish_video(run, *, cached_only=False, replace=False, root=SHARDS):
    """Publish independent cycles. Cached replay first verifies the saved report."""
    run = Path(run).resolve()
    root.mkdir(parents=True, exist_ok=True)
    published = {}

    def publish(decision):
        name = publish_cycle(run, decision, root=root, replace=replace)
        if name:
            published[decision["cycle"]] = name

    report = review(run, cached_only=cached_only, on_decision=publish)
    if cached_only:
        for decision in report["demonstrations"]:
            publish(decision)
    elif report.get("failures"):
        raise RuntimeError(f"Published {published}, deferred cycles: {report['failures']}")
    return published


def publish_cycle(run, decision, *, root, replace=False):
    """Stage outside the sync scan and roll back only this cycle on installation failure."""
    name = f"{run.name}-cycle{decision['cycle']:03d}"
    dest = root / name
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = None
        if decision["clips"]:
            from autotune.learning.data.export import export

            staged = export([run], name, output_dir=Path(tmp), video_reviews={run.name: [decision]})
        backup = None
        if dest.exists():
            old = json.loads((dest / "manifest.json").read_text())
            if old["source_runs"] != [run.name]:
                raise ValueError(f"Unexpected source for {dest}")
            if staged:
                new = json.loads((staged / "manifest.json").read_text())
                if old == dict(new, created=old["created"]):
                    return name
            if not replace:
                raise FileExistsError(f"{dest} differs from the video review. Use --replace to archive it.")
            parent = root.parent / "archive"
            parent.mkdir(exist_ok=True)
            archive = Path(tempfile.mkdtemp(prefix=f"before-video-{run.name[:15]}-", dir=parent))
            backup = dest.rename(archive / dest.name)
        if staged:
            try:
                staged.rename(dest)
            except BaseException:
                if backup:
                    backup.rename(dest)
                raise
            return name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--cached-only", action="store_true", help="Require a matching saved review, never call Astra")
    parser.add_argument("--replace", action="store_true", help="Archive superseded shards outside the sync directory")
    args = parser.parse_args()
    for run in args.runs:
        print(publish_video(run, cached_only=args.cached_only, replace=args.replace))
