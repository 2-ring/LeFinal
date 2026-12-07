"""Run LeRobot's trainer with autotune's fixed train/held-out split.  [runs on Oscar]

LeRobot's own eval_split holds out the last episodes of every task, which would hide any sub-goal
seen only once. This wrapper replaces the split with the one prepare.py wrote (AUTOTUNE_SPLIT),
so training never sees the held-out episodes and the trainer's own eval loss is computed on them.
Every other argument is passed to lerobot_train unchanged.

Usage (Oscar): AUTOTUNE_SPLIT=<work>/split.json python -m autotune.learning.train.lerobot_entry <lerobot-train args>
"""

import copy
import json
import os

import torch
from lerobot.datasets.factory import make_dataset
from lerobot.scripts import lerobot_train


def split_datasets(cfg):
    split = json.loads(open(os.environ["AUTOTUNE_SPLIT"]).read())
    datasets = []
    for episodes in (split["train"], split["holdout"]):
        part = copy.deepcopy(cfg)
        part.dataset.episodes = list(episodes)
        datasets.append(make_dataset(part))
    return datasets[0], datasets[1]


def main() -> None:
    assert torch.cuda.is_available(), "CUDA is not available on this node"
    lerobot_train.make_train_eval_datasets = split_datasets
    lerobot_train.main()


if __name__ == "__main__":
    main()
