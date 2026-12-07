import numpy as np

from autotune.loop import config, reset
from autotune.robot.sensing.camera_model import CameraModel

CFG = config.load()
HOME = {"purple block": (0.30, -0.05, 0.035), "green plate": (0.25, 0.15, 0.015)}


def test_nothing_to_do_when_everything_is_in_place():
    p = reset.plan(HOME, {"purple block": (0.31, -0.05, 0.035), "green plate": HOME["green plate"]}, CFG)
    assert not p.moves and not p.human and set(p.in_place) == set(HOME)


def test_moved_graspable_object_in_reach_gets_an_astra_task():
    p = reset.plan(HOME, {"purple block": (0.25, -0.10, 0.035), "green plate": HOME["green plate"]}, CFG)
    assert [m["object"] for m in p.moves] == ["purple block"] and not p.human
    assert p.moves[0]["to"] == list(HOME["purple block"])


def test_containers_out_of_reach_and_missing_objects_go_to_one_human_request():
    current = {"purple block": (0.50, -0.05, 0.035), "green plate": (0.20, 0.25, 0.015)}
    p = reset.plan(HOME, current, CFG)
    reasons = {h["object"]: h["reason"] for h in p.human}
    assert reasons == {"purple block": "outside the reach band", "green plate": "container moved"} and not p.moves
    p = reset.plan(HOME, {"green plate": HOME["green plate"]}, CFG)
    assert p.human == [{"object": "purple block", "reason": "not found", "to": list(HOME["purple block"])}]


def test_objects_not_located_at_the_start_are_ignored():
    assert not reset.plan({"purple block": None}, {}, CFG).human


def test_restored_checks_objects_and_joints():
    joints = [0.0, -1.6, 1.6, 0.2, 0.2]
    assert reset.restored(HOME, HOME, joints, joints, CFG) == []
    problems = reset.restored(HOME, {"purple block": (0.36, -0.05, 0.035)}, joints, np.add(joints, 0.1), CFG)
    assert any("purple block is 6.0 cm" in p for p in problems)
    assert any("green plate not found" in p for p in problems)
    assert any("arm joints" in p for p in problems)


def test_help_image_marks_targets():
    image = np.zeros((720, 1280, 3), np.uint8)
    p = reset.plan(HOME, {"green plate": (0.20, 0.25, 0.015)}, CFG)
    assert reset.help_image(image, p, CameraModel.load()).any()


def test_held_objects_follow_grasp_and_place_history():
    from autotune.loop.cycle import held_objects
    history = [{"subgoal": "move the open gripper above the red tape", "success": True},
               {"subgoal": "grasp the red tape", "success": True}]
    assert held_objects(history) == {"red tape"}
    assert held_objects(history + [{"subgoal": "place the red tape in the clear bin", "success": True}]) == set()
    assert held_objects([{"subgoal": "grasp the red tape", "success": False}]) == set()
