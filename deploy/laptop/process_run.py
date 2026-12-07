"""Turn recorded runs into training data: clean + label, optional preview, optional export.

    .venv/bin/python deploy/laptop/process_run.py data/runs/<run> [<run> ...] [--preview] [--export NAME [--only-success] [--controller astra|vla]]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lefinal_robot.learning.data.label import label  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--no-verify", action="store_true", help="Segment only; skip the verifier")
    parser.add_argument("--preview", action="store_true", help="Render clean/episode.mp4 per run")
    parser.add_argument("--export", metavar="NAME", help="Write a LeRobot dataset to data/shards/NAME")
    parser.add_argument("--only-success", action="store_true")
    parser.add_argument("--controller", choices=["astra", "vla"])
    args = parser.parse_args()
    for run in args.runs:
        result = label(run, judge=not args.no_verify)
        print(f"{run.name}: {result['clean']['ticks']} ticks, {len(result['segments'])} segments")
        if args.preview:
            from lefinal_robot.learning.data.preview import render
            print(render(run))
    if args.export:
        from lefinal_robot.learning.data.export import export
        export(args.runs, args.export, args.only_success, controller=args.controller)
