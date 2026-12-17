"""Background fine-tuning on Oscar: sync shards, submit a fine-tune, check checkpoints.

    .venv/bin/python -m autotune.deploy.laptop.train setup        # one-time: Oscar training env (~2 min)
    .venv/bin/python -m autotune.deploy.laptop.train sync         # push new/changed shards + code
    .venv/bin/python -m autotune.deploy.laptop.train submit       # sync, then fine-tune on all shards
    .venv/bin/python -m autotune.deploy.laptop.train submit --steps 300   # override config/train.toml
    .venv/bin/python -m autotune.deploy.laptop.train status       # jobs, promoted checkpoint, manifests

A fine-tune starts from the promoted checkpoint (or base MolmoAct2), trains on every synced shard
(older data is replayed), scores parent and child on the same held-out episodes, promotes the child
if it is no worse, and prunes to the promoted checkpoint plus the newest few.
Serve the result with autotune.deploy.laptop.serve.
"""

import argparse
import json

from autotune.learning.train import oscar


def submit(steps: int | None) -> int:
    t, o = oscar.settings()["train"], oscar.settings()["oscar"]
    oscar.sync_code()
    pushed = oscar.sync_shards()
    print(f"synced shards: {pushed or 'none new'}")
    env = {"ROOT": o["root"], "MOLMO_ROOT": o["molmo_root"], "BASE_MODEL": t["base_model"],
           "STEPS": str(steps or t["steps"]), "BATCH": str(t["batch_size"]), "WARMUP": str(t["warmup_steps"]),
           "HOLDOUT_EVERY": str(t["holdout_every"]), "MIN_HOLDOUT": str(t["min_holdout"]),
           "TOLERANCE": str(t["gate_tolerance"]), "KEEP": str(t["keep_checkpoints"])}
    return oscar.submit("train.sbatch", job_name="autotune-train", partition=t["partition"], time=t["time"],
                        constraint=t["gpu_constraint"], env=env)


def status() -> None:
    print(oscar.ssh("squeue --me -h -o '%i %j %T %M %L %R' | grep autotune || echo 'no autotune jobs'").strip())
    print(f"promoted: {oscar.promoted()}")
    for m in oscar.checkpoints():
        metrics, gate = m.get("metrics", {}), m.get("gate", {})
        print(f"  {m['id']}  parent={m['parent']}  shards={len(m['shards'])}  episodes={m['episodes']}  "
              f"steps={m['steps']}  holdout loss {metrics.get('parent_holdout_loss')} -> "
              f"{metrics.get('child_holdout_loss')}  gate={'pass' if gate.get('passed') else 'fail'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["setup", "sync", "submit", "status"])
    parser.add_argument("--steps", type=int, help="override [train] steps")
    a = parser.parse_args()
    if a.command == "setup":
        print(oscar.setup())
    elif a.command == "sync":
        oscar.sync_code()
        print(json.dumps({"pushed": oscar.sync_shards()}))
    elif a.command == "submit":
        job = submit(a.steps)
        print(f"submitted fine-tune job {job}; logs: ~/{oscar.remote('logs')}/autotune-train-{job}.log")
    else:
        status()


if __name__ == "__main__":
    main()
