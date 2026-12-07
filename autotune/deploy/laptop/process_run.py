"""Turn recorded runs into training data: clean + label, optional preview, optional export.

    .venv/bin/python -m autotune.deploy.laptop.process_run data/autotune/runs/<run> [<run> ...] [--preview] [--export NAME [--only-success] [--controllers astra,vla]]
"""

import argparse
from pathlib import Path

from autotune.learning.data.label import label

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--no-verify", action="store_true", help="Segment only; skip the verifier")
    parser.add_argument("--preview", action="store_true", help="Render clean/episode.mp4 per run")
    parser.add_argument("--export", metavar="NAME", help="Write a LeRobot dataset to data/autotune/shards/NAME")
    parser.add_argument("--only-success", action="store_true")
    parser.add_argument("--controllers", default="astra", help="Comma list (default astra; resets are never exported)")
    args = parser.parse_args()
    for run in args.runs:
        result = label(run, judge=not args.no_verify)
        print(f"{run.name}: {result['clean']['ticks']} ticks, {len(result['segments'])} segments")
        if args.preview:
            from autotune.learning.data.preview import render
            print(render(run))
    if args.export:
        from autotune.learning.data.export import export
        export(args.runs, args.export, args.only_success, controllers=tuple(c.strip() for c in args.controllers.split(",")))
