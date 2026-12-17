"""Record a finished fine-tune, gate it against its parent, promote it, prune old checkpoints.  [Oscar]

Layout under ROOT:
  checkpoints/<ckpt_id>/pretrained_model/   weights + processors (what the server loads)
  checkpoints/<ckpt_id>/manifest.json       parent, shards, split sizes, steps, losses, gate verdict
  promoted                                  the ckpt_id being served (absent = base model)
Gate: promote when the child's held-out loss is at most the parent's times (1 + tolerance); both are
LeRobot's eval loss on the same held-out episodes (see lerobot_entry.py).
Pruning keeps the promoted checkpoint plus the newest `keep` others, and deletes work folders.

Usage (Oscar): python -m autotune.learning.train.finalize --root ROOT --ckpt-id ID --parent ID|base
                 --work WORK --run-dir DIR --parent-log LOG --child-log LOG --steps N [--tolerance T] [--keep K]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

EVAL = re.compile(r"step (\d+): eval_loss=([0-9.eE+-]+)")
TRAIN = re.compile(r"step:\s*(\d+)\S*\s.*?loss:\s*([0-9.eE+-]+)")


def eval_losses(log: Path) -> list[tuple[int, float]]:
    return [(int(s), float(v)) for s, v in EVAL.findall(log.read_text(errors="replace"))] if log.exists() else []


def last_train_loss(log: Path) -> float | None:
    found = TRAIN.findall(log.read_text(errors="replace")) if log.exists() else []
    return float(found[-1][1]) if found else None


def promoted(root: Path) -> str:
    path = root / "promoted"
    return path.read_text().strip() if path.exists() else "base"


def promote(root: Path, ckpt_id: str) -> None:
    tmp = root / "promoted.tmp"
    tmp.write_text(ckpt_id + "\n")
    tmp.replace(root / "promoted")


def prune(root: Path, keep: int) -> list[str]:
    current = promoted(root)
    ckpts = sorted((p for p in (root / "checkpoints").iterdir() if p.is_dir()), key=lambda p: p.name)
    others = [p for p in ckpts if p.name != current]
    removed = [p.name for p in others[:-keep]] if keep else [p.name for p in others]
    for name in removed:
        shutil.rmtree(root / "checkpoints" / name, ignore_errors=True)
    return removed


def finalize(a) -> dict:
    root = a.root.expanduser()
    split = json.loads((a.work / "split.json").read_text())
    parent_eval, child_eval = eval_losses(a.parent_log), eval_losses(a.child_log)
    parent_loss = parent_eval[-1][1] if parent_eval else None
    child_loss = child_eval[-1][1] if child_eval else None
    saved = sorted((a.run_dir / "checkpoints").glob("*/pretrained_model"))
    out = root / "checkpoints" / a.ckpt_id
    manifest = {
        "id": a.ckpt_id, "parent": a.parent, "created": datetime.now().isoformat(timespec="seconds"),
        "shards": split["shards"], "episodes": split["episodes"], "frames": split["frames"],
        "train_episodes": len(split["train"]), "holdout_episodes": len(split["holdout"]),
        "steps": a.steps, "norm_tag": split["norm_tag"],
        "metrics": {"parent_holdout_loss": parent_loss, "child_holdout_loss": child_loss,
                    "child_eval_curve": child_eval, "final_train_loss": last_train_loss(a.child_log)},
    }
    if not saved:
        manifest["gate"] = {"passed": False, "reason": "training produced no checkpoint"}
    elif parent_loss is None or child_loss is None:
        manifest["gate"] = {"passed": False, "reason": "missing held-out loss for parent or child"}
    else:
        passed = child_loss <= parent_loss * (1 + a.tolerance)
        manifest["gate"] = {"passed": passed, "tolerance": a.tolerance,
                            "reason": f"child {child_loss:.4f} vs parent {parent_loss:.4f}"}
    if saved:
        out.mkdir(parents=True, exist_ok=True)
        shutil.move(str(saved[-1]), out / "pretrained_model")
        shutil.copy(a.work / "train_norm.json", out / "train_norm.json")
        shutil.copy(a.work / "split.json", out / "split.json")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if manifest["gate"]["passed"]:
        promote(root, a.ckpt_id)
    manifest["promoted_now"] = promoted(root)
    manifest["pruned"] = prune(root, a.keep) if (root / "checkpoints").exists() else []
    if manifest["gate"]["passed"] is False and out.exists() and a.ckpt_id != manifest["promoted_now"]:
        manifest["kept_rejected"] = True
    for tmp in (a.work, a.run_dir):
        shutil.rmtree(tmp, ignore_errors=True)
    if out.exists():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--ckpt-id", required=True)
    p.add_argument("--parent", required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--parent-log", type=Path, required=True)
    p.add_argument("--child-log", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--tolerance", type=float, default=0.02)
    p.add_argument("--keep", type=int, default=2)
    print(json.dumps(finalize(p.parse_args()), indent=2))
