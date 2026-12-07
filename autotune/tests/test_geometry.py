from autotune.judging import geometry
from autotune.loop import config
from autotune.loop.vocabulary import parse

CFG = config.load()
BLOCK = (0.30, -0.05, 0.035)  # located top centre
PLATE = (0.25, 0.15, 0.015)


def test_above_needs_plan_distance_and_clearance():
    assert geometry.above((0.31, -0.05, 0.10), BLOCK, CFG).success is True
    assert geometry.above((0.36, -0.05, 0.10), BLOCK, CFG).success is False   # 6 cm off in plan
    assert geometry.above((0.30, -0.05, 0.045), BLOCK, CFG).success is False  # only 1 cm above the top
    assert geometry.above(None, BLOCK, CFG).success is None


def test_gripper_contact():
    assert geometry.gripper_contact(0.0, 0.29, CFG.contact_margin) is True    # told to close, stopped on the block
    assert geometry.gripper_contact(0.0, 0.01, CFG.contact_margin) is False   # closed on nothing
    assert geometry.gripper_contact(None, 0.3, CFG.contact_margin) is None


def test_grasp_needs_contact_and_the_object_off_its_spot():
    lifted = (0.30, -0.05, 0.12)
    assert geometry.grasp(True, BLOCK, lifted, CFG).success is True
    assert geometry.grasp(True, BLOCK, None, CFG).success is True               # no longer visible on the table
    assert geometry.grasp(True, BLOCK, BLOCK, CFG).success is False             # contact but never left the table
    assert geometry.grasp(False, BLOCK, lifted, CFG).success is False           # it moved, but the jaws closed on nothing
    assert geometry.grasp(None, BLOCK, lifted, CFG).success is None


def test_lift_needs_height():
    assert geometry.lift(True, BLOCK, None, (0.30, -0.05, 0.12), CFG).success is True
    assert geometry.lift(True, BLOCK, None, (0.30, -0.05, 0.06), CFG).success is False


def test_place_uses_the_target_footprint_and_release():
    inside, outside = (0.30, 0.17, 0.05), (0.40, 0.17, 0.05)
    radius = CFG.object("green plate").footprint_radius_m
    assert geometry.place(inside, PLATE, radius, contact=False).success is True
    assert geometry.place(outside, PLATE, radius, contact=False).success is False
    assert geometry.place(inside, PLATE, radius, contact=True).success is False   # still in the gripper
    assert geometry.place(inside, PLATE, None, contact=False).success is None


def test_check_dispatches_by_kind_and_place_at():
    goal = parse("place the purple block at (0.30, -0.05)")
    assert geometry.check(goal, {}, {"purple block": (0.31, -0.05, 0.035)}, None, None, None, CFG).success is True
    goal = parse("place the purple block on the green plate")
    after = {"purple block": (0.26, 0.16, 0.05), "green plate": PLATE}
    assert geometry.check(goal, {"purple block": BLOCK, "green plate": PLATE}, after, None, 1.0, 1.0, CFG).success is True


def test_geometry_is_evidence_for_the_vlm_not_a_verdict():
    goal = parse("move the open gripper above the purple block")
    lines, data = geometry.evidence(goal, {"purple block": BLOCK}, {"purple block": BLOCK}, (0.33, -0.05, 0.10),
                                    0.9, 0.95, CFG)
    assert any("3.0 cm from the purple block in the table plane" in line for line in lines)
    assert any("gripper opening 0.95" in line for line in lines)
    assert data["geometry_suggests"] in (True, False) and "success" not in data
    assert not hasattr(geometry, "combine")
