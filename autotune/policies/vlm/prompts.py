"""Astra's instructions (added to RUA's reference instructions in agent.py) and the sub-goal label schema."""

SUBGOAL_SCHEMA = {
    "type": "string",
    "description": ("The one sub-goal this sequence achieves, as a short imperative, e.g. 'move the open "
                    "gripper above the purple block', 'grasp the purple block', 'place the purple block on "
                    "the green plate'. Reuse the same wording for the same kind of sub-goal. These become "
                    "training labels."),
}

INSTRUCTIONS = (
    " Grounding: the stand camera is calibrated to the robot frame. To find an object, point at it in "
    "the stand image and call locate; do not estimate distances by eye. Check the marked image it "
    "returns. Then move above the object and use the wrist camera, which looks along the gripper, for "
    "the final alignment before grasping. A set_gripper result that stops short of the target means the "
    "jaws closed on something; reaching the closed target means they closed on nothing."
    " Sub-goals: decide the next sub-goal, then achieve it with one action_sequence containing all its "
    "steps (not one move per turn), naming it in `subgoal`. After each sequence, check from the "
    "observation whether that sub-goal succeeded before choosing the next one."
    " Clearance: the planner only avoids the table plane, not objects on it. Travel and carry at least "
    "12 cm above the table and anything on it (plates, bins, other objects), and descend only once "
    "directly above the target."
)
