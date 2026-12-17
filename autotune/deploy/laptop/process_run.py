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
    parser.add_argument("--no-video-review", action="store_true", help="Use legacy per-sequence reviews")
    parser.add_argument("--recover-state", action="store_true",
                        help="Allow offline interpolation of recorded joint states and commands if the trace is missing")
    parser.add_argument("--preview", action="store_true", help="Render clean/episode.mp4 per run")
    parser.add_argument("--export", metavar="NAME", help="Write a LeRobot dataset to data/autotune/shards/NAME")
    parser.add_argument("--only-success", action="store_true")
    parser.add_argument("--controllers", default="astra", help="Comma list (default astra; resets are never exported)")
    args = parser.parse_args()
    from autotune.learning.data.video_export import review, use_video_review

    controllers = tuple(c.strip() for c in args.controllers.split(","))
    video = use_video_review(args.runs, controllers, not args.no_video_review)
    decisions = {} if video else None
    for run in args.runs:
        result = label(run, judge=not (args.no_verify or video), recover_state=args.recover_state)
        print(f"{run.name}: {result['clean']['ticks']} ticks, {len(result['segments'])} segments")
        if video and (args.export or not args.no_verify):
            decisions[run.name] = review(run, cached_only=args.no_verify)["demonstrations"]
        if args.preview:
            from autotune.learning.data.preview import render
            print(render(run))
    if args.export:
        from autotune.learning.data.export import export
        export(args.runs, args.export, args.only_success, controllers=controllers, video_reviews=decisions)
