"""Layer 3: segment a cleaned run by sub-goal and label each segment's outcome.

Segments come straight from the controllers: every Astra action_sequence and every VLA stream
is logged in tools.jsonl with its controller, sub-goal and exact start/end time. Each cleaned
tick (layer 2) is assigned to the segment executing at that moment.

Outcome: autotune.judging.verifier judges each segment from the recorded stand and wrist frames
just before and just after it, with the robot's own report (e.g. the gripper stopping short)
as evidence.

Output: <run>/clean/segments.json and clean/segment_of_tick.npy
Usage: .venv/bin/python -m autotune.learning.data.label <run folder> [--no-verify]
"""

from __future__ import annotations

import bisect
import json
import math
import re
import sys
from itertools import groupby
from pathlib import Path

import numpy as np

from autotune.learning.data.clean import clean, load_jsonl
from autotune.judging.verifier import verify
from autotune.judging.sequences import load_reviews, matching_review, review
from autotune.robot.recording.frames import frame_bytes

SEGMENT_ACTIONS = ("action_sequence", "vla_stream")  # tools.jsonl names that move the arm toward a sub-goal
SETTLE_NS = int(3e8)  # "after" frames are taken this long after the segment ends


def nearest_frame(frames: list[dict], camera: str, t_ns: int, before: bool) -> str | None:
    cam = [f for f in frames if f["camera"] == camera]
    times = [f["t_ns"] for f in cam]
    i = bisect.bisect_right(times, t_ns) - 1 if before else bisect.bisect_left(times, t_ns)
    return cam[i]["file"] if 0 <= i < len(cam) else None


def robot_result_summary(text: str) -> str:
    """The parts of a controller's result text that matter for judging: outcomes and gripper stops."""
    bits = re.findall(r"(stopped_short|completed|limited|Stopped at [^\"\\.;]*|Reached [0-9.]+ rad)", text)
    return "; ".join(dict.fromkeys(bits)) or text[:200] or "no detail"


def label(run: Path, judge: bool = True, *, recover_state: bool = False) -> dict:
    report = clean(run, recover_state=recover_state)
    z = np.load(run / "clean" / "timeline.npz")
    meta = json.loads((run / "meta.json").read_text())
    frames = load_jsonl(run / "frames.jsonl") if judge else []
    actions = [r for r in load_jsonl(run / "tools.jsonl")
               if r["name"] in SEGMENT_ACTIONS and r.get("started_ns") and r.get("finished_ns")]
    segments, assigned, overlapping = [], np.full(len(z["t_ns"]), -1), 0
    for k, action in enumerate(actions):
        a, b = action["started_ns"], action["finished_ns"]
        ticks = np.where((z["t_ns"] >= a) & (z["t_ns"] <= b))[0]
        overlapping += int((assigned[ticks] >= 0).sum())
        ticks = ticks[assigned[ticks] < 0]  # a tick belongs to the first segment whose span covers it
        assigned[ticks] = k
        segments.append({"index": k, "controller": action.get("controller", "astra"),
                         "subgoal": action.get("subgoal") or "(unlabelled)",
                         "start_ns": a, "end_ns": b, "seconds": round((b - a) / 1e9, 2),
                         "ticks": [int(ticks[0]), int(ticks[-1])] if len(ticks) else None,
                         "n_ticks": int(len(ticks)), "robot_result": robot_result_summary(action["text"]),
                         "is_error": action["is_error"]})
        if isinstance(action.get("data"), dict) and action["data"].get("corrective_demo"):
            # An interruption may have left a motion log without a live verdict.
            segments[-1]["training_eligible"] = False
    live = load_jsonl(run / "attempts.jsonl") if (run / "attempts.jsonl").exists() else []
    reviews = load_reviews(run)
    for action, seg in zip(actions, segments):
        data = action.get("data")
        if not isinstance(data, dict) or not data.get("demo_started_ns"):
            continue
        # A completed tool call is a durable job even if the process stopped before review.
        row = matching_review(action, reviews)
        if judge and (not row or row["verdict"].get("error")):
            row = review(run, meta["task"], action)
            reviews[data["call_id"]] = row
        seg.update(training_eligible=False, verdict_source="background", verdict=row["verdict"] if row else {})
    # Optional offline annotations classify checks in older reviews without
    # changing the original evidence, intent or verdict.
    notes = run / "trajectory_checks.json"
    if notes.exists():
        for note in json.loads(notes.read_text()):
            row = reviews.get(note["call_id"])
            if row and row["t_ns"] == note["review_ns"]:
                row["trajectory_check"] = note
    apply_live_verdicts(segments, actions, live, reviews)
    if judge:
        for seg in segments:
            if seg.get("verdict_source") in ("live", "background"):
                continue
            before = {c: nearest_frame(frames, c, seg["start_ns"], True) for c in ("stand", "wrist")}
            after = {c: nearest_frame(frames, c, seg["end_ns"] + SETTLE_NS, False) for c in ("stand", "wrist")}
            cameras = [c for c in before if before[c] and after[c]]
            verdict = verify(seg["subgoal"], {c: frame_bytes(run / before[c]) for c in cameras},
                             {c: frame_bytes(run / after[c]) for c in cameras},
                             robot_result=seg["robot_result"], task=meta["task"])
            seg["verdict"] = verdict.to_dict()
            seg["verdict_files"] = {"before": before, "after": after}
            print(f"[{seg['index']}] {seg['controller']:5s} {'OK  ' if verdict.success else 'FAIL'} "
                  f"{seg['subgoal']} — {verdict.scene_effect}", flush=True)
    out = {"task": meta["task"], "clean": report, "segments": segments,
           "unassigned_ticks": int((assigned < 0).sum()), "overlapping_ticks": overlapping}
    np.save(run / "clean" / "segment_of_tick.npy", assigned)
    (run / "clean" / "segments.json").write_text(json.dumps(out, indent=2))
    pending = [reviews[s["call_id"]] | {"cycle": s["cycle"], "demo_try": s["demo_try"], "segment": s["index"]}
               for s in segments if s.get("needs_review")]
    (run / "clean" / "review_queue.json").write_text(json.dumps(pending, indent=2))
    if pending:
        print(f"{len(pending)} Astra sequence(s) flagged in {run}/clean/review_queue.json", flush=True)
    return out


def completed_motion(seg, action, *, max_adjustment_m=.001):
    """Distinguish a small pose solver adjustment from an execution stop."""
    try:
        result = action["data"]["result"]
        steps = result["steps"]
        if len(steps) != seg["step_count"] or not all(steps):
            return False
        records = [arm["record"] for step in steps for arm in step]
        if any(r["phase"]["completion"]["outcome"] != "completed" for r in records):
            return False
        phase = result["phase"]
        if not seg["is_error"]:
            return phase["state"] == "completed"
        # Only a one-step approach can use this exception. All physical commands
        # must have finished, including any simultaneous gripper command.
        if (len(steps) != 1 or phase["state"] != "stopped"
                or phase["failure"]["stage"] != "execution"
                or not phase["failure"]["detail"].startswith("A motion was limited")
                or any(r["label"] not in ("move_to_pose", "set_gripper") for r in records)):
            return False
        poses = [r["command"] for r in records if r["label"] == "move_to_pose"]
        if len(poses) != 1 or poses[0].get("path_limited"):
            return False
        limit = poses[0]["pose_limited"]
        return (limit["reason"] == "stalled" and 0 <= limit["position_shortfall_meters"] <= max_adjustment_m
                and 0 <= limit["orientation_shortfall_radians"] <= math.radians(1))
    except (AttributeError, KeyError, TypeError):
        return False


def physical_progress(seg, action, row, *, max_adjustment_m=.001):
    """Classify partial evidence without rewriting the original sequence verdict."""
    checks = seg["verdict"].get("intent_checks")
    if not isinstance(checks, list) or not checks or not completed_motion(
            seg, action, max_adjustment_m=max_adjustment_m):
        return None
    note = row.get("trajectory_check", {})
    progress, unresolved = False, []
    for check in checks:
        if (not isinstance(check, dict) or "met" not in check
                or not check.get("requirement") or not check.get("evidence")):
            return None
        kind = check.get("kind", "physical")
        # Older reviews lack kinds. Only classify the exact annotated requirements.
        if "kind" not in check and check["requirement"] in note.get("positioning_requirements", []):
            kind = "positioning"
        if note.get("requirement") == check["requirement"] and note.get("evidence"):
            kind = note["kind"]
        if check["met"] is True:
            progress |= kind != "inspection"
        elif check["met"] is None or check["met"] is False:
            unresolved.append((kind, check["met"]))
        else:
            return None
    if not progress or not unresolved:
        return None
    if all(kind == "inspection" and met is None for kind, met in unresolved):
        return "physical checks passed"
    if all(kind == "positioning" for kind, _ in unresolved):
        return "partial positioning"
    if all(met is None for _, met in unresolved) and not seg["is_error"]:
        return "uncertain intermediate motion"
    return None


def single_command(action, label, outcome, state):
    """Match an actual single-command result, excluding combined arm/gripper moves."""
    try:
        result = action["data"]["result"]
        (step,) = result["steps"]
        (arm,) = step
        command = arm["record"]
        return (len(action["arguments"]["steps"]) == 1 and result["phase"]["state"] == state
                and command["label"] == label and command["phase"]["completion"]["outcome"] == outcome)
    except (KeyError, TypeError, ValueError):
        return False


def reviewed_stop(row):
    """Only the requested release pose may be disputed. Preserve the failed verdict."""
    verdict = row["verdict"]
    note = row.get("trajectory_check") or verdict.get("stop_review")
    if (not isinstance(note, dict) or note.get("object_secure") is not True
            or note.get("harmful_contact") is not False or note.get("unintended_displacement") is not False
            or not isinstance(note.get("evidence"), str) or not note["evidence"].strip()):
        return None
    checks = verdict.get("intent_checks")
    if not isinstance(checks, list) or not all(isinstance(c, dict) and c.get("requirement")
                                               and c.get("evidence") for c in checks):
        return None
    if not any(c.get("met") is True for c in checks):
        return None
    disputed = [c for c in checks if c.get("met") is not True]
    if not disputed and verdict["sequence_success"] is True:
        return note
    if (len(disputed) == 1 and disputed[0].get("met") is False
            and disputed[0]["requirement"] == note.get("requirement")):
        return note
    return None


def object_progress(row):
    """Require an observed change to the object, independently of the motion intent."""
    verdict = row["verdict"]
    note = row.get("trajectory_check") or {}
    progress = note.get("object_progress", verdict.get("object_progress"))
    if (verdict.get("sequence_success") is not True or not isinstance(progress, dict)
            or progress.get("kind") not in ("grasped", "lifted", "moved_toward_target")
            or not isinstance(progress.get("evidence"), str) or not progress["evidence"].strip()):
        return None
    return progress


def drop_unproductive_prefixes(span):
    """Evaluate each disconnected episode after resolving contextual bridges."""
    groups = [list(group) for eligible, group in groupby(span, key=lambda s: s["training_eligible"])
              if eligible]
    for group in groups[:-1]:
        # A gain that was undone before this cut cannot justify the episode.
        if group[-1].get("object_progress"):
            continue
        for seg in group:
            seg.update(training_eligible=False, training_exclusion="no verified object progress before gap")


def reviewed_approach(seg, action, row, assessment):
    """Require a completed pose and positive scene evidence before looking for later confirmation."""
    if (assessment.get("kind") != "approach" or assessment.get("harmful_contact") is not False
            or not isinstance(assessment.get("evidence"), str) or not assessment["evidence"].strip()
            or not seg.get("n_ticks") or seg["verdict"]["success"]):
        return False
    shifted = assessment.get("unintended_displacement")
    if shifted is True:
        if (assessment.get("minor_target_shift") is not True or assessment.get("still_graspable") is not True
                or seg["verdict"]["sequence_success"] is not True):
            return False
    elif shifted is not False:
        return False
    state = "stopped" if seg["is_error"] else "completed"
    if not single_command(action, "move_to_pose", "completed", state):
        return False
    cmd = action["data"]["result"]["steps"][0][0]["record"].get("command") or {}
    if cmd.get("path_limited") or (cmd.get("pose_limited") and not seg["is_error"]):
        return False
    # Only a later verified outcome may support this slightly larger solver adjustment.
    if seg["verdict"]["sequence_success"] is True:
        checks = seg["verdict"].get("intent_checks")
        return (isinstance(checks, list) and bool(checks)
                and all(isinstance(c, dict) and c.get("met") is True for c in checks)
                and completed_motion(seg, action, max_adjustment_m=.002))
    return physical_progress(seg, action, row, max_adjustment_m=.002) == "partial positioning"


def recover_approaches(span, approaches, started_ns):
    """Walk back from verified object progress or completion through adjacent reviewed poses."""
    target = None
    for seg in reversed(span):
        if (seg["training_eligible"] and seg.get("n_ticks") and not seg.get("included_by_context")
                and seg["verdict"]["sequence_success"] is True
                and (seg.get("object_progress") or seg["verdict"]["success"])):
            target = seg
        elif target and seg["index"] in approaches:
            shifted, check = approaches[seg["index"]]
            if shifted and (target["index"] != seg["index"] + 1
                            or target.get("object_progress", {}).get("kind") != "grasped"):
                target = None
                continue
            if not seg["training_eligible"] or seg.get("included_by_context"):
                seg.pop("training_exclusion", None)
                reason = "minor shift confirmed by grasp" if shifted else "approach confirmed by outcome"
                seg.update(training_eligible=True, demo_started_ns=started_ns, included_by_context=True,
                           selection_reason=reason,
                           confirmed_by=target["index"], trajectory_check=check)
        else:
            target = None


def verified_progress(seg, action, kind):
    """Require a completed physical action and an independently reviewed change."""
    verdict = seg["verdict"]
    checks = verdict.get("intent_checks")
    scene = verdict.get("approach_review") or {}
    return (bool(seg.get("n_ticks")) and not seg["is_error"] and not verdict.get("error")
            and seg.get("object_progress", {}).get("kind") == kind
            and verdict.get("sequence_success") is True and isinstance(checks, list) and bool(checks)
            and all(isinstance(c, dict) and c.get("met") is True for c in checks)
            and scene.get("harmful_contact") is False and has_evidence(scene)
            and single_command(action, "set_gripper" if kind == "grasped" else "move_to_pose",
                               "completed", "completed"))


def has_evidence(check):
    return isinstance(check.get("evidence"), str) and bool(check["evidence"].strip())


def recover_settled_pinch(span, actions, valid_reviews, started_ns):
    """Minor settling during closure requires an immediately confirmed lift."""
    for pinch, lift in zip(span, span[1:]):
        i = pinch["index"]
        if (i not in valid_reviews or lift["index"] != i + 1 or not lift["training_eligible"]
                or not verified_progress(lift, actions[i+1], "lifted")
                or lift["verdict"]["approach_review"].get("unintended_displacement") is not False
                or not verified_progress(pinch, actions[i], "grasped")):
            continue
        scene = pinch["verdict"]["approach_review"]
        note = valid_reviews[i].get("trajectory_check", {})
        check = scene if "closure_settling" in scene else note
        if (scene.get("kind") != "other" or scene.get("unintended_displacement") is not True
                or check.get("closure_settling") is not True or not has_evidence(check)):
            continue
        pinch.pop("training_exclusion")
        pinch.update(training_eligible=True, demo_started_ns=started_ns, included_by_context=True,
                     selection_reason="settled pinch confirmed by lift", confirmed_by=lift["index"],
                     trajectory_check=check)


def reviewed_transport(span, actions, valid_reviews, started_ns):
    """An explicit, review-bound cut may retain a carry before a failed release."""
    carry = []
    for seg, release in zip(span, span[1:]):
        i = seg["index"]
        progress = seg.get("object_progress", {}).get("kind")
        scene = seg["verdict"].get("approach_review") or {}
        if (i not in valid_reviews or progress not in ("lifted", "moved_toward_target") or seg.get("training_exclusion")
                or scene.get("unintended_displacement") is not False or scene.get("kind") != "other"
                or not verified_progress(seg, actions[i], progress)):
            carry.clear()
            continue
        carry.append(seg)
        note = valid_reviews[i].get("trajectory_check", {})
        if (progress != "moved_toward_target" or note.get("transport_cut") is not True
                or not has_evidence(note) or release["index"] != i + 1 or i+1 not in valid_reviews
                or release["verdict"].get("sequence_success") is not False
                or not single_command(actions[i+1], "set_gripper", "completed", "completed")):
            continue
        for part in carry:
            part.update(training_eligible=True, demo_started_ns=started_ns,
                        selection_reason="reviewed transport before failed release", trajectory_check=note)
        return


def apply_continuous_demo(span, actions, record, reviews):
    """Collect verified spans across reviewed breaks in a successful trajectory."""
    details = record["details"]
    pending_stops = set()
    valid_reviews = {}
    approaches = {}
    before_gaps = []
    streak = []
    for number, seg in enumerate(span, 1):
        action = actions[seg["index"]]
        data = action.get("data") or {}
        row = matching_review(action, reviews)
        verdict = row["verdict"] if row else {}
        for key in ("included_by_context", "selection_reason", "trajectory_check", "training_exclusion",
                    "object_progress", "confirmed_by"):
            seg.pop(key, None)
        if row and (progress := object_progress(row)):
            seg["object_progress"] = progress
        seg.update(training_eligible=False, verdict_source="background", verdict=verdict,
                   intent=data.get("intent"), call_id=data.get("call_id"), cycle=record["cycle"],
                   demo_try=number, step_count=len((action.get("arguments") or {}).get("steps", [])))
        seg["needs_review"] = ("sequence_success" in verdict and verdict["sequence_success"] is None
                               and not verdict.get("error"))
        if streak and streak[-1]["verdict"]["success"]:
            # Keep reviewing cleanup, but never train it. A slip invalidates the
            # earlier completion and the action that undid it.
            if verdict.get("success") is False:
                before_gaps.clear()
                streak.clear()
                seg["training_exclusion"] = "lost subgoal"
            else:
                seg["training_exclusion"] = "after verified completion"
            continue
        valid = (seg["step_count"] and seg["intent"] and data.get("corrective_demo")
                 and data.get("sequence") == number and data.get("demo_started_ns") == record["started_ns"]
                 and seg["subgoal"] == record["goal"] and not verdict.get("error")
                 and isinstance(verdict.get("success"), bool) and "sequence_success" in verdict)
        outcome = verdict.get("sequence_success")
        if not valid or (outcome is not None and not isinstance(outcome, bool)):
            # Missing/mismatched reviews cannot establish what happened.
            before_gaps.clear()
            streak.clear()
            continue
        valid_reviews[seg["index"]] = row
        note = row.get("trajectory_check") or {}
        assessment = verdict.get("approach_review") or note.get("approach_review") or {}
        # Timestamp-matched annotations may fill missing fields on older reviews only.
        shifted = assessment.get("unintended_displacement") is True
        if (shifted and "minor_target_shift" not in assessment
                and "still_graspable" not in assessment and isinstance(note.get("evidence"), str)
                and note["evidence"].strip()):
            assessment = dict(assessment, minor_target_shift=note.get("minor_target_shift"),
                              still_graspable=note.get("still_graspable"), shift_evidence=note["evidence"])
        if reviewed_approach(seg, action, row, assessment):
            approaches[seg["index"]] = (shifted, assessment if shifted else note or assessment)
        if assessment.get("kind") == "retreat" or assessment.get("harmful_contact") is True or shifted:
            # Even a minor shift breaks the streak until the next grasp confirms it.
            seg["training_exclusion"] = "retreat, harmful contact or unintended displacement"
            before_gaps.extend(streak)
            streak.clear()
            continue
        if single_command(action, "move_to_pose", "stopped_short", "stopped"):
            pending_stops.add(seg["index"])
            seg["needs_review"] = True
            seg["training_exclusion"] = "stopped pose awaiting contextual review"
            before_gaps.extend(streak)
            streak.clear()
            continue
        if outcome is True and (not seg["is_error"] or completed_motion(seg, action)):
            if seg["is_error"]:
                seg["selection_reason"] = "completed adjusted pose"
            streak.append(seg)
            continue
        reason = physical_progress(seg, action, row) if outcome is not True else None
        if seg["is_error"] and outcome is None and not reason:
            # An execution error with no reliable assessment of its effect.
            before_gaps.clear()
            streak.clear()
            continue
        if reason:
            seg["selection_reason"] = reason
            if "trajectory_check" in row:
                seg["trajectory_check"] = row["trajectory_check"]
        if reason == "physical checks passed" or (reason == "partial positioning" and len(span) == 1):
            # A sole approach has an independent live verdict on its exact end state.
            streak.append(seg)
            continue
        # Preserve candidates until we know which breaks can be bridged.
        before_gaps.extend(streak)
        streak.clear()
    final = record.get("verdict") or {}
    if (record.get("stopped_by") not in ("fault", "error") and final.get("success") is True and not final.get("error")
            and details["demo_started_ns"] == record["started_ns"] and details.get("sequences") == len(span)):
        if streak and streak[-1]["verdict"]["success"]:
            streak = before_gaps + streak
            # Only one supported intermediate motion may bridge two anchors.
            # The exporter also checks feedback on both sides before joining.
            for left, right in zip(streak, streak[1:]):
                if left.get("n_ticks") == 0 or right.get("n_ticks") == 0:
                    continue
                if right["demo_try"] != left["demo_try"] + 2 or right["index"] != left["index"] + 2:
                    continue
                middle = span[left["demo_try"]]  # demo_try is one-based
                if middle["index"] in pending_stops:
                    # Only an immediate, verified release from that same pose qualifies.
                    release = actions[right["index"]]
                    note = reviewed_stop(reviews[middle["call_id"]])
                    if (note and middle.get("n_ticks") != 0
                            and left["verdict"]["sequence_success"] is True
                            and right["verdict"]["sequence_success"] is True
                            and right["verdict"]["success"] is True and not right["is_error"]
                            and single_command(release, "set_gripper", "completed", "completed")):
                        middle.pop("training_exclusion")
                        middle.update(needs_review=False, selection_reason="verified in-place release",
                                      trajectory_check=note, training_eligible=True,
                                      demo_started_ns=record["started_ns"], included_by_context=True)
                    continue
                if (middle.get("n_ticks") != 0 and middle.get("selection_reason")
                        in ("partial positioning", "uncertain intermediate motion")):
                    middle.update(training_eligible=True, demo_started_ns=record["started_ns"],
                                  included_by_context=True)
        for seg in streak:
            if seg.get("n_ticks") == 0:
                seg["training_exclusion"] = "no recorded motion"
                continue
            seg.update(training_eligible=True, demo_started_ns=record["started_ns"])
        if streak and streak[-1]["verdict"]["success"] and streak[-1]["training_eligible"]:
            recover_approaches(span, approaches, record["started_ns"])
            recover_settled_pinch(span, actions, valid_reviews, record["started_ns"])
        elif not any(s["training_eligible"] for s in span):
            reviewed_transport(span, actions, valid_reviews, record["started_ns"])
        drop_unproductive_prefixes(span)


def apply_live_verdicts(segments: list[dict], actions: list[dict], live: list[dict], reviews=None) -> None:
    """Keep a streak provisional until its final chunk completes the assigned sub-goal."""
    streak = []
    for record in live:
        if not record.get("controller") or "finished_ns" not in record:
            continue
        span = [s for s in segments if s["controller"] == record["controller"]
                and record["started_ns"] <= s["start_ns"] <= s["end_ns"] <= record["finished_ns"]]
        verdict = record.get("verdict") or {}
        if record.get("phase") != "demo" or record["controller"] != "astra":
            streak.clear()
            if verdict.get("success") is not None:
                for seg in span:
                    seg["verdict"], seg["verdict_source"] = verdict, "live"
            continue

        if "demo_started_ns" in (record.get("details") or {}):
            streak.clear()
            apply_continuous_demo(span, actions, record, reviews or {})
            continue

        # Preserve the four-step admission rule for historical single-sequence attempts.
        intent = (record.get("details") or {}).get("intent")
        for seg in span:
            action = actions[seg["index"]]
            steps = (action.get("arguments") or {}).get("steps", [])
            seg.update(step_count=len(steps), verdict_source="live", training_eligible=False,
                       verdict=verdict if seg is span[-1] else {"success": None})
        if not span:
            streak.clear()
            continue

        seg = span[-1]
        data = actions[seg["index"]].get("data")
        declared = data.get("intent") if isinstance(data, dict) else None
        clean_motion = (not seg["is_error"] and 1 <= seg["step_count"] <= 4
                        and record.get("stopped_by") not in ("fault", "error"))
        if intent is None and declared is None and "sequence_success" not in verdict:
            # Historical recordings only verified the final sequence. Never infer earlier successes.
            streak.clear()
            seg.update(training_eligible=clean_motion and verdict.get("success") is True,
                       demo_started_ns=record["started_ns"])
            continue

        seg.update(intent=intent, cycle=record.get("cycle"), demo_try=record.get("demo_try"))
        if not (len(span) == 1 and clean_motion and isinstance(intent, str) and intent.strip()
                and intent == declared and verdict.get("sequence_success") is True
                and isinstance(verdict.get("success"), bool) and isinstance(seg["demo_try"], int)
                and record.get("goal") == seg["subgoal"] and seg["cycle"] is not None):
            streak.clear()
            continue

        if streak:
            prev = streak[-1]
            if (prev["cycle"] != seg["cycle"] or prev["subgoal"] != seg["subgoal"]
                    or prev["demo_try"] + 1 != seg["demo_try"] or prev["index"] + 1 != seg["index"]):
                streak.clear()
        streak.append(seg)
        if verdict["success"]:
            # The final attempt's timestamp identifies this checkpoint for every retained chunk.
            for chunk in streak:
                chunk.update(training_eligible=True, demo_started_ns=record["started_ns"])
            streak.clear()


if __name__ == "__main__":
    result = label(Path(sys.argv[1]), judge="--no-verify" not in sys.argv)
    print(json.dumps({k: v for k, v in result.items() if k != "segments"}, indent=2))
