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
                summary = await run_cycle(session, args.task, vla=vla, astra=astra, reset_controller=resetter,
                                          subgoal=args.subgoal, dry_run=args.dry_run)
                session.outcome["cycle"] = summary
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
    print(f"Cycle outcome: {summary and summary.get('outcome')}  ({run_dir})")
    if run_dir is None or args.dry_run or args.no_process:
        return 0
    from autotune.learning.data.export import export
    from autotune.learning.data.label import label
    label(run_dir)
    if (summary or {}).get("demo"):
        export([run_dir], run_dir.name, only_success=False, controllers=("astra",))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("--subgoal", help="Skip the proposal and use this vocabulary sub-goal")
    parser.add_argument("--dry-run", action="store_true", help="No motion: propose, snapshot, VLA dry run; no reset/demo")
    parser.add_argument("--no-park", action="store_true", help="Leave the arm holding at the end")
    parser.add_argument("--no-process", action="store_true", help="Skip labelling and the shard export")
    sys.exit(asyncio.run(main(parser.parse_args())))
