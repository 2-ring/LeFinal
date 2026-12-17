"""Reproduction checks with paper-level values and synthetic inputs only."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from experiments.benchmark import summarize as bench
from experiments.human.validate import validate
from autotune.learning.train.prepare import holdout_episodes

ROOT = Path(__file__).resolve().parents[1]


def test_paper_aggregates():
    expected = [(0, 0, 0), (40, 0, 13.3), (10, 5, 6.7), (30, 20, 23.3),
                (40, 55, 50), (40, 45, 43.3), (50, 60, 56.7)]
    assert [tuple(round(v, 1) for v in bench.groups(row))
            for row in (bench.TABLE1 | bench.TABLE3).values()] == expected
    assert len(bench.CONTROLS) == 2 and not any(bench.CONTROLS.values())


def test_figure(tmp_path):
    path = tmp_path / "figure.svg"
    bench.figure(path, bench.TABLE1)
    assert len(ET.parse(path).findall(".//{*}rect")) == 17  # background, legend, twelve bars


def test_independent_trials(tmp_path):
    path = tmp_path / "scores.csv"
    header = "method,task,trial,success\n"
    rows = [f"Base,{i},{j},{int(i <= 2)}\n" for i in range(1, 7) for j in range(1, 6)]
    path.write_text(header + "".join(rows))
    assert bench.score(path)["Base"] == (100, 100, 0, 0, 0, 0)
    for bad in [rows[:-1], rows + rows[:1], ["Base,3,2,2\n"], ["Other,1,1,0\n"]]:
        path.write_text(header + "".join(bad))
        with pytest.raises(ValueError):
            bench.score(path)


@pytest.mark.parametrize("method,count", [("FT-2", 25), ("FT-3", 49)])
def test_no_silent_dataset_substitution(tmp_path, method, count):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps({"total_episodes": count}))
    with pytest.raises(ValueError, match="demonstrations"):
        validate(method, tmp_path)


def test_calibrated_training_configuration():
    folder = ROOT / "experiments/calibrated"
    split = json.loads((folder / "expected_split.json").read_text())
    assert split["holdout"] == holdout_episodes(split["episodes"], every=10, minimum=1)
    assert sorted(split["train"] + split["holdout"]) == list(range(113))
    assert split["train_frames"] + split["holdout_frames"] == split["frames"] == 18307
    listed = {line.split("  ")[1].split("/")[1] for line in (folder / "shards.sha256").read_text().splitlines()}
    assert listed == set(split["shards"])
