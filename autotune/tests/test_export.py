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


def test_checked_pause_rejects_gripper_excursion_and_missing_data():
    from autotune.learning.data.continuity import check_pause

    times = np.arange(50) * 100_000_000
    samples = dict(joint_ns=times, joints=np.zeros((50, 5)), gripper_ns=times, gripper=np.zeros(50))
    start, end = 25_000_000, 4_855_000_000
    samples["joints"][20, 0] = np.radians(1.9)
    assert check_pause(samples, start, end)["joined"]
    samples["gripper"][20] = 0.07
    assert check_pause(samples, start, end)["reason"] == "gripper movement"
    samples["gripper"][20] = np.nan
    assert not check_pause(samples, start, end)["joined"]
    samples["gripper"] = np.zeros(45)
    samples["gripper_ns"] = np.delete(times, np.arange(20, 25))
    assert not check_pause(samples, start, end)["joined"]
    assert not check_pause({}, start, end)["joined"]


def test_single_gripper_dropout_inside_stationary_hold():
    from autotune.learning.data.continuity import check_pause, stable_grip

    times = np.arange(11) * 100_000_000
    grip_times = np.delete(times, [3, 4])
    grip_times[3] += 1_236_000  # 301.236 ms between readings, as in the red tape lift
    samples = dict(joint_ns=times, joints=np.zeros((11, 5)), gripper_ns=grip_times, gripper=np.full(9, .02))
    start, end = times[0], times[-1]
    result = check_pause(samples, start, end)
    assert result["joined"] and result["gripper_gap_s"] == .301236
    assert not stable_grip(samples, start, end)  # moving approach
    assert not check_pause(samples, times[3], end)["joined"]
    assert not check_pause(samples, start, times[4])["joined"]
    assert not check_pause(samples | dict(joint_ns=grip_times, joints=np.zeros((9, 5))), start, end)["joined"]
    repeated = samples | dict(gripper_ns=np.delete(grip_times, [5, 6]), gripper=np.full(7, .02))
    assert not check_pause(repeated, start, end)["joined"]
    grip_times[3] = grip_times[2] + 350_000_000
    assert check_pause(samples, start, end)["joined"]
    grip_times[3] += 1
    assert not check_pause(samples, start, end)["joined"]


def test_gripper_dropout_does_not_override_movement_checks():
    from autotune.learning.data.continuity import check_pause

    times = np.arange(11) * 100_000_000
    samples = dict(joint_ns=times, joints=np.zeros((11, 5)),
                   gripper_ns=np.delete(times, [3, 4]), gripper=np.zeros(9))
    samples["gripper"][3] = .001  # even a small change across the gap blocks the exception
    assert not check_pause(samples, 0, times[-1])["joined"]
    samples["gripper"][3] = 0
    samples["gripper"][5] = .07
    assert check_pause(samples, 0, times[-1])["reason"] == "gripper movement"
    samples["gripper"][5] = 0
    samples["joints"][4, 0] = np.radians(3)
    assert check_pause(samples, 0, times[-1])["reason"] == "joint movement"


def test_join_requires_the_same_successful_streak():
    from autotune.learning.data.export import same_demo

    left = dict(controller="astra", training_eligible=True, intent="align", cycle=1, demo_started_ns=100,
                subgoal="grasp the tape", index=1, demo_try=1)
    right = dict(left, index=2, demo_try=2, intent="lift")
    assert same_demo(left, right)
    for change in (dict(index=3), dict(demo_try=3), dict(controller="vla"), dict(cycle=2),
                   dict(subgoal="place the tape"), dict(training_eligible=False), dict(demo_started_ns=200)):
        assert not same_demo(left, right | change)


def test_stop_requires_stable_grip_even_during_trimmed_holds():
    from autotune.learning.data.continuity import stable_grip

    feedback = dict(gripper_ns=np.arange(10)*100_000_000, gripper=np.full(10, .3))
    assert stable_grip(feedback, 0, 900_000_000)
    feedback["gripper"][4] = .5
    assert not stable_grip(feedback, 0, 900_000_000)
    assert not stable_grip({}, 0, 900_000_000)
