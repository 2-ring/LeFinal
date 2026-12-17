"""Oscar may retain shards after local archival."""
import json

from autotune.learning.train.prepare import ARCHIVED_RUN, shard_dirs


def test_archived_hover_excluded_before_training_and_holdout(tmp_path):
    def add(name, run):
        shard = tmp_path / "shards" / name
        shard.mkdir(parents=True)
        (shard / "manifest.json").write_text(json.dumps({"source_runs": [run]}))
        return shard

    add(ARCHIVED_RUN, ARCHIVED_RUN)
    add("renamed-copy", ARCHIVED_RUN)
    assert shard_dirs(tmp_path) == []
    fresh = add("new-hover", "new-run")
    assert shard_dirs(tmp_path) == [fresh]
