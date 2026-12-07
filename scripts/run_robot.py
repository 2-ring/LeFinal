"""Run a goal on the SO-101 with Astra, the VLA, or the VLA with Astra taking over.

    .venv/bin/python scripts/run_robot.py --controller astra "Pick up the purple block and put it on the green plate."
    .venv/bin/python scripts/run_robot.py --controller vla --max-seconds 20 "grasp the purple block"
    .venv/bin/python scripts/run_robot.py --controller vla,astra "grasp the purple block"
    .venv/bin/python scripts/run_robot.py --controller vla --dry-run "grasp the purple block"   # streams nothing

Checks the station first (arm, both cameras, calibration), records the whole session to
data/robot_runs/<time>-<goal>/, verifies each attempt from before/after views, then labels the
run (clean + sub-goal segments) and parks the arm unless told not to.
Needs: bash rua/station.sh start; for the VLA, the Oscar server (scripts/oscar/start.sh).
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lefinal_robot.controllers import attempt_and_verify, run_with_fallback  # noqa: E402
from lefinal_robot.robot import Robot  # noqa: E402


def make(name: str, dry_run: bool):
    if name == "astra":
        from lefinal_robot.controllers.astra import AstraController
        return AstraController()
    if name == "vla":
        from lefinal_robot.controllers.vla import VLAController
        return VLAController(dry_run=dry_run)
    raise SystemExit(f"unknown controller {name!r} (astra, vla)")


async def main(args) -> int:
    controllers = [make(n.strip(), args.dry_run) for n in args.controller.split(",")]
    async with Robot.connect() as robot:
        problems = await robot.check()
        if problems:
            print("Not ready:\n  " + "\n  ".join(problems))
            return 2
        try:
            async with robot.session(args.goal, [c.name for c in controllers]) as session:
                if len(controllers) == 1:
                    result = await attempt_and_verify(session, controllers[0], args.goal, args.max_seconds)
                    print(f"[{result.controller}] verified {'success' if result.success else 'not successful'}: "
                          f"{result.verdict.evidence or result.report}")
                else:
                    await run_with_fallback(session, args.goal, controllers, args.max_seconds)
                run_dir = session.log.dir
        finally:
            for controller in controllers:
                getattr(controller, "close", lambda: None)()
            if not args.no_park:
                await robot.park()
    if not args.no_label:
        from lefinal_robot.data.label import label
        label(run_dir)
        print(f"Labelled: {run_dir / 'clean' / 'segments.json'}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("goal")
    parser.add_argument("--controller", default="astra", help="astra, vla, or an ordered fallback list like vla,astra")
    parser.add_argument("--max-seconds", type=float, default=None, help="Bound on each attempt")
    parser.add_argument("--dry-run", action="store_true", help="VLA: build observations and convert actions, stream nothing")
    parser.add_argument("--no-park", action="store_true", help="Leave the arm holding at the end")
    parser.add_argument("--no-label", action="store_true", help="Skip clean + segment labelling after the run")
    sys.exit(asyncio.run(main(parser.parse_args())))
