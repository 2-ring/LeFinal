"""Verify split and normalization directly against external calibrated shards."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def extract(root, shards):
    import pyarrow.parquet as pq

    checksums = {}
    for line in (HERE / "shards.sha256").read_text().splitlines():
        digest, filename = line.split("  ", 1)
        checksums[filename] = digest

    episodes, states, actions = [], [], []
    offset = 0
    for name in shards:
        paths = sorted((root / "shards" / name / "data").rglob("*.parquet"))
        if not paths:
            raise FileNotFoundError(f"Missing data for {name}")
        for path in paths:
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != checksums[path.relative_to(root).as_posix()]:
                raise ValueError(f"Unexpected shard contents: {path}")
            rows = pq.read_table(path, columns=["episode_index", "observation.state", "action"])
            episodes.append(rows["episode_index"].to_numpy() + offset)
            states.append(np.stack(rows["observation.state"].to_pylist()).astype("float32"))
            actions.append(np.stack(rows["action"].to_pylist()).astype("float32"))
        offset = int(episodes[-1][-1]) + 1
    return dict(episode=np.concatenate(episodes), state=np.concatenate(states), action=np.concatenate(actions))


def verify(data, split):
    from autotune.learning.train.prepare import holdout_episodes, stats

    ids = data["episode"]
    np.testing.assert_array_equal(np.unique(ids), np.arange(split["episodes"]))
    held = holdout_episodes(split["episodes"], every=10, minimum=1)
    np.testing.assert_array_equal(held, split["holdout"])
    train = ~np.isin(ids, held)
    np.testing.assert_array_equal(np.unique(ids[train]), split["train"])
    np.testing.assert_equal([len(ids), train.sum(), (~train).sum()],
                            [split["frames"], split["train_frames"], split["holdout_frames"]])
    reference = json.loads((HERE / "expected_norm.json").read_text())["metadata_by_tag"]["autotune"]
    for key in ("state", "action"):
        values = data[key]
        if values.shape != (len(ids), 6) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key} matrix")
        actual = stats(values[train])
        for metric, expected in reference[key + "_stats"].items():
            np.testing.assert_allclose(actual[metric], expected, rtol=1e-4, atol=1e-4)
    print(f"{len(split['shards'])} shards, {split['episodes']} episodes, {len(ids):,} frames")
    print(f"Train: {train.sum():,} frames. Holdout: {(~train).sum():,} frames.")
    print("Training-only state and action statistics match the calibrated run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Parent of the external shards directory")
    args = parser.parse_args()
    split = json.loads((HERE / "expected_split.json").read_text())
    verify(extract(args.root, split["shards"]), split)
