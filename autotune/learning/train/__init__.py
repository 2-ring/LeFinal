"""Background fine-tuning of MolmoAct2 on Oscar: sync shards, fine-tune with replay, gate, promote.

Laptop: autotune.learning.train.oscar (+ autotune.deploy.laptop.train). Oscar: prepare, lerobot_entry,
finalize (stdlib + LeRobot only), run by autotune/deploy/oscar/train.sbatch.
"""
