"""Run one sub-goal cycle on the SO-101: propose -> snapshot -> VLA -> judge -> reset -> Astra demo.

    .venv/bin/python -m autotune.deploy.laptop.run_cycle "Pick up the purple block and put it on the green plate."
    .venv/bin/python -m autotune.deploy.laptop.run_cycle "..." --subgoal "grasp the purple block"
    .venv/bin/python -m autotune.deploy.laptop.run_cycle "..." --dry-run    # no motion: propose, snapshot, VLA dry run

Records the whole session to data/autotune/runs/<time>-<task>/ (every phase in attempts.jsonl),
then labels the run and exports a shard data/autotune/shards/<run>/ (Astra demo segments; the VLA
attempt stays in the run, tagged, and is excluded from the shard; resets are never exported).
Needs: bash autotune/deploy/laptop/station.sh start, the Oscar MolmoAct2 server, OPENAI_API_KEY.
"""

import argparse
import asyncio
import sys

from autotune.loop.cycle import run_cycle
from autotune.robot.robot import Robot


async def main(args) -> int:
    from autotune.policies.vla.controller import VLAController
    from autotune.policies.vlm.controller import AstraController

    vla = VLAController(dry_run=args.dry_run)
    astra = AstraController(label_with_goal=True)  # the demo is labelled with the cycle's sub-goal
    resetter = AstraController(name="reset", label_with_goal=True)
    run_dir, summary = None, None
    async with Robot.connect() as robot:
        problems = await robot.check()
        if problems:
            print("Not ready:\n  " + "\n  ".join(problems))
            return 2
        try:
            async with robot.session(args.task, ["vla", "astra", "reset"], enable=not args.dry_run) as session:
                run_dir = session.log.dir
                # Task loop: one cycle per sub-goal; once a sub-goal succeeds (VLA or Astra) move on to the
                # next proposal, until Astra says the task is done or the cycle budget runs out.
                history, cycles = [], []
                for n in range(1, args.max_cycles + 1):
                    summary = await run_cycle(session, args.task, vla=vla, astra=astra, reset_controller=resetter,
                                              subgoal=args.subgoal if n == 1 else None, history=history,
                                              cycle=n, dry_run=args.dry_run)
                    cycles.append(summary)
                    outcome = summary.get("outcome")
                    print(f"[cycle {n}] {summary.get('subgoal', '')} -> {outcome}", flush=True)
                    if outcome == "task_done" or args.dry_run or not args.until_done:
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
                session.outcome["cycles"] = cycles
        finally:  # report cleanup problems; never replace the original error
            try:
                vla.close()
            except Exception as error:
                print(f"closing the VLA client failed: {type(error).__name__}: {error}")
            if not (args.dry_run or args.no_park):
                try:
                    await robot.park()
                except Exception as error:
                    print(f"park failed: {type(error).__name__}: {error}; check the arm")
    print(f"Last cycle outcome: {summary and summary.get('outcome')}  ({run_dir})")
    if run_dir is None or args.dry_run or args.no_process:
        return 0
    from autotune.learning.data.export import export
    from autotune.learning.data.label import label
    label(run_dir)
    if any(c.get("demo") for c in (session_cycles(run_dir) or [])):
        export([run_dir], run_dir.name, only_success=True, controllers=("astra",))
    return 0


def session_cycles(run_dir) -> list[dict]:
    """Cycle summaries recorded in the run's attempts.jsonl."""
    import json
    path = run_dir / "attempts.jsonl"
    return [json.loads(l) for l in path.open() if '"phase": "cycle"' in l] if path.exists() else []


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("--subgoal", help="Skip the proposal and use this vocabulary sub-goal")
    parser.add_argument("--dry-run", action="store_true", help="No motion: propose, snapshot, VLA dry run; no reset/demo")
    parser.add_argument("--no-park", action="store_true", help="Leave the arm holding at the end")
    parser.add_argument("--no-process", action="store_true", help="Skip labelling and the shard export")
    parser.add_argument("--until-done", action="store_true", help="Keep cycling sub-goals until the task is done")
    parser.add_argument("--max-cycles", type=int, default=8, help="Cycle budget with --until-done (default 8)")
    sys.exit(asyncio.run(main(parser.parse_args())))
