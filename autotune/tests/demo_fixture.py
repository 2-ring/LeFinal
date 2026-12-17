"""A recorded three-sequence correction for offline data tests."""


def demo():
    actions, segments, reviews = [], [], {}
    for i in range(1, 4):
        start = i * 1_000_000_000
        end = start + 200_000_000
        data = dict(intent=f"move {i}", call_id=str(i), demo_started_ns=1, sequence=i, corrective_demo=True)
        actions.append(dict(name="action_sequence", controller="astra", subgoal="lift", started_ns=start,
                            finished_ns=end, text="ok", is_error=False, arguments={"steps": [{}]*5}, data=data))
        segments.append(dict(index=i-1, controller="astra", subgoal="lift", start_ns=start, end_ns=end,
                             is_error=False))
        reviews[str(i)] = dict(call_id=str(i), started_ns=start, finished_ns=end, goal="lift",
                               intent=data["intent"], verdict=dict(sequence_success=True, success=i == 3))
    reviews["1"]["verdict"]["object_progress"] = dict(kind="grasped", evidence="Both jaws now hold the block.")
    final = dict(controller="astra", phase="demo", goal="lift", cycle=1, started_ns=1,
                 finished_ns=4_000_000_000, details=dict(sequences=3, demo_started_ns=1),
                 verdict=dict(success=True), stopped_by="finished")
    return actions, segments, reviews, final
