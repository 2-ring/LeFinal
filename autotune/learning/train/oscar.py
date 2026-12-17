"""Laptop-side access to the Oscar training/serving area: settings, SSH, sync, job submission.

Oscar layout under [oscar] root (config/train.toml):
  shards/<shard_id>/        synced copies of data/autotune/shards/<shard_id>/ (LeRobot + manifest.json)
  checkpoints/<ckpt_id>/    pretrained_model/, manifest.json, train_norm.json, split.json
  promoted                  ckpt id currently promoted (absent = base model)
  code/                     the Oscar-side modules (autotune.learning.train) and deploy/oscar scripts
  train-env/                Python env for training (deploy/oscar/setup.sh)
  logs/                     job logs; logs/<ckpt_id>/ per fine-tune
"""

from __future__ import annotations

import json
import shlex
import subprocess
import tomllib
from functools import cache
from pathlib import Path

from autotune.paths import CONFIG_DIR, PACKAGE, SHARDS

OSCAR_FILES = ["__init__.py", "prepare.py", "lerobot_entry.py", "finalize.py"]


@cache
def settings() -> dict:
    return tomllib.loads((CONFIG_DIR / "train.toml").read_text())


def ssh_alias() -> str:
    return settings()["oscar"]["ssh"]


def remote(path: str = "") -> str:
    """A path under the Oscar root, relative to the Oscar home (for rsync/ssh)."""
    root = settings()["oscar"]["root"].removeprefix("~/")
    return f"{root}/{path}".rstrip("/")


def ssh(command: str, *, check: bool = True, capture: bool = True) -> str:
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", ssh_alias(), "bash -lc " + shlex.quote(command)],
                            capture_output=capture, text=True)
    if check and result.returncode:
        raise RuntimeError(f"ssh failed ({result.returncode}): {command}\n{result.stderr}")
    return result.stdout if capture else ""


def rsync(src: str, dst: str, *extra: str) -> None:
    subprocess.run(["rsync", "-a", "--delete", *extra, "-e", "ssh -o BatchMode=yes", src, dst], check=True)


def sync_code() -> None:
    """Copy the Oscar-side modules and job scripts (stdlib + LeRobot only; no laptop imports)."""
    code = remote("code")
    ssh(f"mkdir -p {code}/autotune/learning/train {code}/deploy && touch {code}/autotune/__init__.py "
        f"{code}/autotune/learning/__init__.py")
    train = PACKAGE / "learning" / "train"
    subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", *[str(train / f) for f in OSCAR_FILES],
                    f"{ssh_alias()}:{code}/autotune/learning/train/"], check=True)
    rsync(str(PACKAGE / "deploy" / "oscar") + "/", f"{ssh_alias()}:{code}/deploy/")


def local_shards() -> list[Path]:
    return sorted(p.parent for p in SHARDS.glob("*/manifest.json"))


def remote_shards() -> dict[str, dict]:
    out = ssh(f"cd {remote('shards')} 2>/dev/null && for d in */; do echo \"${{d%/}} $(cat \"$d/manifest.json\" "
              f"| tr -d '\\n')\"; done || true")
    found = {}
    for line in out.splitlines():
        name, _, manifest = line.partition(" ")
        try:
            found[name] = json.loads(manifest)
        except json.JSONDecodeError:
            pass
    return found


def sync_shards(names: list[str] | None = None) -> list[str]:
    """Push local shards that are missing on Oscar or whose manifest changed. Returns pushed names."""
    have = remote_shards()
    ssh(f"mkdir -p {remote('shards')}")
    pushed = []
    for shard in local_shards():
        if names and shard.name not in names:
            continue
        manifest = json.loads((shard / "manifest.json").read_text())
        if have.get(shard.name) == manifest:
            continue
        rsync(str(shard) + "/", f"{ssh_alias()}:{remote('shards')}/{shard.name}/")
        pushed.append(shard.name)
    return pushed


def setup() -> str:
    """Create the Oscar training env if it is missing (login node, ~1-2 min)."""
    o = settings()["oscar"]
    if ssh(f"test -x {remote('train-env/bin/python')} && echo yes || true").strip() == "yes":
        return "train-env already present"
    sync_code()
    return ssh(f"bash {remote('code/deploy/setup.sh')} {shlex.quote(o['root'])} {shlex.quote(o['molmo_root'])}")


def submit(script: str, *, job_name: str, partition: str, time: str, constraint: str | None,
           env: dict[str, str]) -> int:
    exports = ",".join(["ALL", *(f"{k}={v}" for k, v in env.items())])
    args = [f"--job-name={job_name}", f"--partition={partition}", f"--time={time}",
            "--output=logs/%x-%j.log", f"--export={exports}"]
    if constraint:
        args.append(f"--constraint={shlex.quote(constraint)}")
    ssh(f"mkdir -p {remote('logs')}")
    job = ssh(f"cd {remote()} && sbatch --parsable {' '.join(args)} code/deploy/{script}").strip()
    return int(job.split(";")[0])


def promoted() -> str:
    return ssh(f"cat {remote('promoted')} 2>/dev/null || echo base").strip()


def checkpoints() -> list[dict]:
    """Every checkpoint manifest on Oscar, oldest first."""
    text = ssh(f"for f in {remote('checkpoints')}/*/manifest.json; do [ -f \"$f\" ] && cat \"$f\"; echo; done")
    decoder, found, i = json.JSONDecoder(), [], 0
    while (i := text.find("{", i)) != -1:
        obj, i = decoder.raw_decode(text, i)
        found.append(obj)
    return found
