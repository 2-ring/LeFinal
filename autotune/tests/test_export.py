import numpy as np

from autotune.learning.data.export import contiguous_runs

DT = int(1e9 / 30)


def test_contiguous_ticks_stay_one_episode():
    t = np.arange(10) * DT
    runs = contiguous_runs(np.arange(10), t)
    assert len(runs) == 1 and list(runs[0]) == list(range(10))


def test_gaps_split_episodes():
    t = np.r_[np.arange(5) * DT, 10 * DT * 10 + np.arange(4) * DT]  # a dropped hold between tick 4 and 5
    runs = contiguous_runs(np.arange(9), t)
    assert [list(r) for r in runs] == [[0, 1, 2, 3, 4], [5, 6, 7, 8]]


def test_empty_segment_has_no_runs():
    assert contiguous_runs(np.array([], int), np.array([])) == []
