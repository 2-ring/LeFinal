"""Run Molmo with periodic Astra checks and verified corrective demonstrations on the SO-101.

    .venv/bin/python -m autotune.deploy.laptop.run_cycle "Pick up the purple block and put it on the green plate."
    .venv/bin/python -m autotune.deploy.laptop.run_cycle "..." --until-done
    .venv/bin/python -m autotune.deploy.laptop.run_cycle "..." --subgoal "grasp the purple block"
    .venv/bin/python -m autotune.deploy.laptop.run_cycle "..." --dry-run    # no motion: propose, snapshot, VLA dry run

Records the whole session to data/autotune/runs/<time>-<task>/ (every phase in attempts.jsonl),
then exports Astra video selections after the session to data/autotune/shards/<run>-cycleNNN/.
Needs: bash autotune/deploy/laptop/station.sh start, the Oscar MolmoAct2 server, OPENAI_API_KEY.
"""

import argparse
import asyncio
import sys

from autotune.deploy.laptop.parking import park_after_session
from autotune.judging.sequences import SequenceReviews
from autotune.loop.cycle import run_cycle
from autotune.robot.robot import Robot


async def main(args) -> int:
    from autotune.policies.vla.controller import VLAController
    from autotune.policies.vlm.controller import AstraController

    vla = VLAController(dry_run=args.dry_run)
    process = not (args.dry_run or args.no_process)
    video = getattr(args, "video_review", True)
    training_jobs = []
    export_lock = asyncio.Lock()
    resetter = AstraController(name="reset", label_with_goal=True)
    run_dir, summary = None, None
    session = None
    park_failed = False
    async with Robot.connect() as robot:
        problems = await robot.check()
        if problems:
            print("Not ready:\n  " + "\n  ".join(problems))
            return 2
        try:
            async with robot.session(args.task, ["vla", "astra", "reset"], enable=not args.dry_run) as session:
                run_dir = session.log.dir
                reviews = SequenceReviews(session.log, args.task) if process and not video else None
                astra = AstraController(demo=True, on_sequence=reviews.submit if reviews else None)
                # Task loop: one cycle per sub-goal; once a sub-goal succeeds (VLA or Astra) move on to the
                # next proposal, until Astra says the task is done or the cycle budget runs out.
                history, cycles = [], []
                session.outcome["cycles"] = cycles
                for n in range(1, args.max_cycles + 1):
                    summary = await run_cycle(session, args.task, vla=vla, astra=astra, reset_controller=resetter,
                                              subgoal=args.subgoal if n == 1 else None, history=history,
                                              cycle=n, dry_run=args.dry_run)
                    cycles.append(summary)
                    outcome = summary.get("outcome")
                    print(f"[cycle {n}] {summary.get('subgoal', '')} -> {outcome}", flush=True)
                    if session.outcome.get("withdrawal_pending"):
                        print("Stopping before handoff. Clearance after release is unconfirmed.", flush=True)
                        if reviews:
                            training_jobs.extend(reviews.take_pending())
                        break
                    if process and video and "demo" in summary:
                        session.log.checkpoint()
                    elif reviews and (outcome == "demo_succeeded" or
                                      (outcome == "task_done" and summary.get("demo", {}).get("success"))):
                        # Snapshot traces before moving on. Only the exporter waits for reviews.
                        training_jobs.append(asyncio.create_task(
                            checkpoint_demo(session, summary, reviews.take_pending(), export_lock)))
                    elif reviews:
                        training_jobs.extend(reviews.take_pending())
                    if outcome in ("task_done", "controller_fault") or args.dry_run or not args.until_done:
                        break
                    if outcome == "retry_cap":
                        print(f"Stopping: {summary.get('reason')}.", flush=True)
                        break
                    if outcome == "reset_failed":
                        print("Stopping: the scene could not be restored for a demo.", flush=True)
                        break
                    by = "vla" if outcome == "vla_succeeded" else "astra"
                    history.append({"subgoal": summary.get("subgoal"), "by": by,
                                    "success": outcome in ("vla_succeeded", "demo_succeeded"),
                                    "reach": summary.get("reach_warnings", [])})
        finally:  # report cleanup problems; never replace the original error
            try:
                vla.close()
            except Exception as error:
                print(f"closing the VLA client failed: {type(error).__name__}: {error}")
            if not (args.dry_run or args.no_park):
                park_failed = not await park_after_session(robot, session)
    # Release the lease and park before waiting on any remaining training work.
    results = await asyncio.gather(*training_jobs, return_exceptions=True)
    if any("shard" in cycle for cycle in cycles):
        session.log.write("outcome.json", session.outcome)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    print(f"Last cycle outcome: {summary and summary.get('outcome')}  ({run_dir})")
    if session.outcome.get("trace_error"):
        return 1
    if run_dir is not None and process:
        from autotune.learning.data.label import label
        label(run_dir, judge=False)
        demos = [cycle for cycle in cycles if "demo" in cycle]
        if video and demos:
            from autotune.learning.data.video_export import publish_video

            shards = await asyncio.to_thread(publish_video, run_dir)
            for demo in demos:
                demo["shard"] = shards.get(demo["cycle"])
                session.log.append("attempts.jsonl", {"phase": "checkpoint", "cycle": demo["cycle"],
                                                      "selection": "astra_video", "shard": demo["shard"]})
            session.log.write("outcome.json", session.outcome)
    if park_failed or session.outcome.get("withdrawal_pending"):
        return 1
    return 1 if summary and summary.get("outcome") == "controller_fault" else 0


def checkpoint_demo(session, summary, jobs=(), lock=None):
    """Flush while the recorder is active and return an export coroutine for the scheduler."""
    session.log.checkpoint()
    return export_when_ready(session.log, summary, jobs, lock or asyncio.Lock())


async def export_when_ready(log, summary, jobs, lock):
    await asyncio.gather(*jobs)
    # Each exporter writes the same run/clean files. Serialize those writes.
    async with lock:
        try:
            await publish_demo(log, summary)
        except (Exception, SystemExit) as error:
            print(f"[training] cycle {summary['cycle']} export deferred: {error}", flush=True)
            log.append("attempts.jsonl", {"phase": "checkpoint", "cycle": summary["cycle"],
                                          "shard": None, "error": str(error)})
            if isinstance(error, SystemExit):
                raise RuntimeError(str(error)) from error
            raise


async def publish_demo(log, summary: dict) -> None:
    cycle, started = summary["cycle"], summary["demo"]["started_ns"]

    def save():
        from autotune.learning.data.export import save_demo
        return save_demo(log.dir, cycle, started)

    shard = await asyncio.to_thread(save)
    summary["shard"] = shard.name if shard else None
    log.append("attempts.jsonl", {"phase": "checkpoint", "cycle": cycle, "shard": summary["shard"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("--subgoal", help="Skip the proposal and use this vocabulary sub-goal")
    parser.add_argument("--dry-run", action="store_true", help="No motion: propose, snapshot, VLA dry run; no reset/demo")
    parser.add_argument("--no-park", action="store_true", help="Leave the arm holding at the end")
    parser.add_argument("--no-process", action="store_true", help="Skip labelling and the shard export")
    parser.add_argument("--video-review", action=argparse.BooleanOptionalAction, default=True,
                        help="Use Astra's full two-camera review for export (default). Disable for sequence reviews.")
    parser.add_argument("--until-done", action="store_true", help="Keep cycling sub-goals until the task is done")
    parser.add_argument("--max-cycles", type=int, default=8, help="Cycle budget with --until-done (default 8)")
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args)))
