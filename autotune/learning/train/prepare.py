"""Merge active synced shards into one training dataset and fix its held-out split.  [runs on Oscar]

Active shards are merged on every fine-tune, so older data is replayed alongside new data.
The held-out split is deterministic in merged order (every Nth episode), so a parent and its child
checkpoint are scored on the same episodes. Normalisation stats are computed from the training
episodes only and written under the "autotune" norm tag with the keys MolmoAct2 expects
(state_stats, action_stats).

Writes <work>/dataset/ (LeRobot), <work>/train_norm.json and <work>/split.json.
Usage (Oscar, train-env python): python -m autotune.learning.train.prepare --root ROOT --work WORK
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

NORM_TAG = "autotune"
# The original 119-frame hover used the previous follower calibration. A copy can
# remain on Oscar after archiving locally because shard sync only pushes additions.
ARCHIVED_RUN = "20261212-222214-pick-up-the-wooden-block-and-place-it-on"


def shard_dirs(root: Path) -> list[Path]:
    active = []
    for path in sorted((root / "shards").glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        if path.parent.name == ARCHIVED_RUN or ARCHIVED_RUN in manifest.get("source_runs", []):
            print(f"Skipping {path.parent.name} (contains archived hover demonstration)")
            continue
        active.append(path.parent)
    return active


def holdout_episodes(n: int, every: int, minimum: int) -> list[int]:
    held = [i for i in range(n) if i % every == every - 1]
    if len(held) < minimum and n > minimum:
        held = list(range(n - minimum, n))
    return held


def stats(x: np.ndarray) -> dict:
    return {k: v.tolist() for k, v in dict(mean=x.mean(0), std=x.std(0), min=x.min(0), max=x.max(0),
                                          q01=np.quantile(x, 0.01, axis=0),
                                          q99=np.quantile(x, 0.99, axis=0)).items()}


def prepare(root: Path, work: Path, every: int, minimum: int) -> dict:
    # The offline statistics check only needs NumPy.
    import pandas as pd
    from lerobot.datasets.aggregate import aggregate_datasets

    shards = shard_dirs(root)
    if not shards:
        raise SystemExit(f"no active shards under {root / 'shards'}")
    dataset = work / "dataset"
    aggregate_datasets(repo_ids=[f"local/{s.name}" for s in shards], aggr_repo_id="local/autotune_train",
                       roots=shards, aggr_root=dataset)
    frames = pd.concat(pd.read_parquet(p) for p in sorted(dataset.glob("data/**/*.parquet")))
    n = int(frames["episode_index"].max()) + 1
    holdout = holdout_episodes(n, every, minimum)
    train = [i for i in range(n) if i not in set(holdout)]
    if not train:
        raise SystemExit("the held-out split leaves no training episodes")
    rows = frames[frames["episode_index"].isin(train)]
    norm = {f"{name}_stats": stats(np.stack(rows[key].to_numpy()))
            for name, key in (("state", "observation.state"), ("action", "action"))}
    (work / "train_norm.json").write_text(json.dumps({"metadata_by_tag": {NORM_TAG: norm}}, indent=2))
    split = {"shards": [s.name for s in shards], "episodes": n, "frames": len(frames),
             "train": train, "holdout": holdout, "norm_tag": NORM_TAG,
             "train_frames": int(len(rows)), "holdout_frames": int(len(frames) - len(rows))}
    (work / "split.json").write_text(json.dumps(split, indent=2))
    return split


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--holdout-every", type=int, default=5)
    parser.add_argument("--min-holdout", type=int, default=1)
    a = parser.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    s = prepare(a.root.expanduser(), a.work.expanduser(), a.holdout_every, a.min_holdout)
    print(json.dumps({k: v for k, v in s.items() if k not in ("train", "holdout")} |
                     {"train_episodes": len(s["train"]), "holdout_episodes": len(s["holdout"])}, indent=2))
