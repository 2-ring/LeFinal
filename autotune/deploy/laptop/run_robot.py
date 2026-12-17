"""Run a goal on the SO-101 with Astra, the VLA, or the VLA with Astra taking over.

    .venv/bin/python -m autotune.deploy.laptop.run_robot --controller astra "Pick up the purple block and put it on the green plate."
    .venv/bin/python -m autotune.deploy.laptop.run_robot --controller vla --max-seconds 20 "grasp the purple block"
    .venv/bin/python -m autotune.deploy.laptop.run_robot --controller vla,astra "grasp the purple block"
    .venv/bin/python -m autotune.deploy.laptop.run_robot --controller vla --dry-run "grasp the purple block"   # no motion

Checks the station first (arm, both cameras, calibration), records the whole session to
data/autotune/runs/<time>-<goal>/, verifies each attempt from before/after views (controllers listed
as a,b are tried in order until one is verified successful), then labels the run (clean +
sub-goal segments) and parks the arm unless told not to.
Needs: bash autotune/deploy/laptop/station.sh start; for the VLA, the Oscar server (scripts/oscar/start.sh).
"""

import argparse
import asyncio
import sys

from autotune.deploy.laptop.parking import park_after_session
from autotune.loop import attempt
from autotune.robot.robot import Robot


def make(name: str, dry_run: bool):
    if name == "astra":
        from autotune.policies.vlm.controller import AstraController
        return AstraController()
    if name == "vla":
        from autotune.policies.vla.controller import VLAController
        return VLAController(dry_run=dry_run)
    raise SystemExit(f"unknown controller {name!r} (astra, vla)")


async def main(args) -> int:
    names = [n.strip() for n in args.controller.split(",")]
    if args.dry_run and names != ["vla"]:
        raise SystemExit("--dry-run is VLA-only (it streams nothing); use --controller vla")
    controllers = [make(n, args.dry_run) for n in names]
    run_dir = None
    park_failed = False
    session = None
    async with Robot.connect() as robot:
        problems = await robot.check()
        if problems:
            print("Not ready:\n  " + "\n  ".join(problems))
            return 2
        try:
            # a dry run never enables (or later parks) the arm: nothing moves
            async with robot.session(args.goal, names, enable=not args.dry_run) as session:
                run_dir = session.log.dir
                attempts = []
                for controller in controllers:  # in order, until one is verified successful
                    result = await attempt(session, controller, args.goal, args.max_seconds)
                    attempts.append({"controller": result.controller, "success": result.success,
                                     "stopped_by": result.stopped_by})
                    print(f"[{result.controller}] {'verified success' if result.success else 'not verified'} "
                          f"({result.stopped_by}): {result.verdict.evidence or result.report}", flush=True)
                    if result.success or result.stopped_by == "fault":
                        break
                session.outcome["attempts"] = attempts
        finally:  # cleanup problems are reported, never allowed to replace the original error
            for controller in controllers:
                try:
                    getattr(controller, "close", lambda: None)()
                except Exception as error:
                    print(f"closing {controller.name} failed: {type(error).__name__}: {error}")
            if not (args.no_park or args.dry_run):
                park_failed = not await park_after_session(robot, session)
                if not park_failed and run_dir is not None and names == ["astra"]:
                    try:
                        await asyncio.sleep(.3)
                        frame = await robot.station.camera_jpeg("stand")
                        (run_dir / "parked-stand.jpg").write_bytes(frame.jpeg)
                    except Exception as error:
                        print(f"Could not save parked image: {error}")
    if park_failed or session.outcome.get("trace_error"):
        return 1
    if run_dir is not None and not args.no_label:
        from autotune.learning.data.label import label
        label(run_dir)
        print(f"Labelled: {run_dir / 'clean' / 'segments.json'}")
    return 1 if attempts and attempts[-1]["stopped_by"] == "fault" else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("goal")
    parser.add_argument("--controller", default="astra", help="astra, vla, or an ordered fallback list like vla,astra")
    parser.add_argument("--max-seconds", type=float, default=None, help="Bound on each attempt")
    parser.add_argument("--dry-run", action="store_true", help="VLA only: observe, infer and convert actions; never enables, streams or parks")
    parser.add_argument("--no-park", action="store_true", help="Leave the arm holding at the end")
    parser.add_argument("--no-label", action="store_true", help="Skip clean + segment labelling after the run")
    sys.exit(asyncio.run(main(parser.parse_args())))
