"""Load the deployed LeRobot weights and use the project's recovery data processors."""
import os
from pathlib import Path

import torch
from safetensors import safe_open
from lerobot.policies.molmoact2.processor_molmoact2 import make_molmoact2_pre_post_processors
from lerobot_entry import lerobot_train, main, split_datasets

make_policy = lerobot_train.make_policy


def checked_policy(*args, **kwargs):
    policy = make_policy(*args, **kwargs)
    base = Path(os.environ["ASTRA_POLICY"])
    assert Path(policy.config.pretrained_path) == base
    # Check the actual expert before the first update, independently of CLI parsing.
    trainable = {k: v for k, v in policy.named_parameters() if v.requires_grad}
    assert trainable and all("action_expert" in k for k in trainable)
    name = min(trainable, key=lambda k: trainable[k].numel())
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as weights:
        actual = trainable[name].detach().cpu()
        assert torch.equal(actual, weights.get_tensor(name).to(actual.dtype))
    print(f"Verified LeRobot {base.name} expert parameter {name}. "
          f"Trainable parameters: {sum(p.numel() for p in trainable.values())}", flush=True)
    return policy


def recovery_processors(policy_cfg, **kwargs):
    # Saved zero-shot processors shift two joints. These exports already pair state
    # and target in midpoint degrees, with percent gripper and training-only stats.
    assert policy_cfg.norm_tag == "autotune" and Path(policy_cfg.norm_stats_path).is_file()
    assert policy_cfg.joint_signs is None and policy_cfg.joint_offsets is None
    return make_molmoact2_pre_post_processors(policy_cfg)


if __name__ == "__main__":
    lerobot_train.make_policy = checked_policy
    lerobot_train.make_pre_post_processors = recovery_processors
    main()
