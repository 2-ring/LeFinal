"""Astra's instructions (added to RUA's reference instructions in agent.py) and the sub-goal label schema."""

from autotune.loop.config import load


SUBGOAL_SCHEMA = {
    "type": "string", "minLength": 1,
    "description": ("The one sub-goal this sequence achieves, as a short imperative, e.g. 'move the open "
                    "gripper above the purple block', 'grasp the purple block', 'place the purple block on "
                    "the green plate'. Reuse the same wording for the same kind of sub-goal. These become "
                    "training labels."),
}

INTENT_SCHEMA = {
    "type": "string", "minLength": 1,
    "description": ("Before moving, state the observable result you intend this sequence to achieve "
                    "toward the assigned sub-goal. For example, 'Center the open jaws above the block'."),
}

HELD_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["stand", "wrist"],
    "description": ("Before moving farther after a test lift, give current visible evidence that the "
                    "object rose with the jaws and remains held. Omit when reopening in place."),
    "properties": {
        "stand": {"type": "string", "minLength": 1, "description": "How is the object clear of its support?"},
        "wrist": {"type": "string", "minLength": 1, "description": "What remains between the fingers?"},
    },
}

SUBGOAL_INSTRUCTIONS = (
    " Give each action_sequence a short imperative subgoal describing only what that sequence "
    "attempts. Use separate subgoals for approach, descent, close, test lift, carry and release."
)

INSTRUCTIONS = (
    " Use locate on the latest stand view for an initial hover. Mark the target surface and, if "
    "visible, the fixed finger's red strip. Verify the marks. Estimates can be off by centimetres. "
    "Recheck at hover and after any nudge."
    " RUA guards the table plane but cannot see objects. Keep travel and carry at least 12 cm above "
    "the table and obstacles. Preview a forward tilt for distant targets. Descend slowly with open "
    "jaws only over the target. Check the actual pose after each move."
    " The red finger is fixed. The white finger closes from the right of the wrist view. Straddle "
    "opposing surfaces or pinch a rim from inside and outside. Check depth from the stand. "
    "Back clear before realigning."
    " Use one action_sequence per turn, separate from sensing and preview. Inspect before closing. "
    "Close alone, then check contact and test retention with a short lift before carrying. "
    "If empty or slipping, stop carrying, reopen in place when clear and reassess. "
    "Release in place. Withdraw vertically clear of the destination before finishing and verify "
    "placement with the gripper clear. Finish with the issue if blocked or uncertain."
)


def height_hints() -> str:
    heights = ", ".join(f"{obj.names[0]} {obj.height_m:g}" for obj in load().objects if obj.names)
    return (f" Nominal top heights in metres for locate on this table ({heights}). "
            "Use the height of the clicked surface. A bin floor is near 0, its rim is at the top.")
