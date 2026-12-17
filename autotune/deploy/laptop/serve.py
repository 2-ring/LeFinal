"""Serve a fine-tuned MolmoAct2 checkpoint on Oscar and relay it to this laptop for the VLA controller.

    .venv/bin/python -m autotune.deploy.laptop.serve start              # promoted checkpoint (or base)
    .venv/bin/python -m autotune.deploy.laptop.serve start --checkpoint ckpt-...|base
    .venv/bin/python -m autotune.deploy.laptop.serve stop

`start` submits a server job (one GPU on [serve] partition, default gpu, 2 h), waits until the model is loaded (~3-4 min),
then keeps an SSH relay open on 127.0.0.1:<[serve] local_port> until Ctrl+C. Point the controller at it:
    VLA_ENDPOINT=tcp/127.0.0.1:17451 VLA_DEPLOYMENT=lefinal-so101-tuned .venv/bin/python -m autotune.deploy.laptop.run_robot --controller vla ...
Swapping checkpoints = stop, then start again (the policy server loads one checkpoint per process).
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from autotune.learning.train import oscar
from autotune.paths import ROOT

TUNNEL = ROOT / "scripts" / "oscar" / "tunnel.py"   # the team's relay (job's compute node -> local port)


def wait_ready(job: int, deployment: str) -> None:
    log = f"{oscar.remote('logs')}/autotune-serve-{job}.log"
    while True:
        state = oscar.ssh(f"squeue -h -j {job} -o %T || true").strip()
        if oscar.ssh(f"grep -q 'Policy server ready: deployment={deployment} ' {log} 2>/dev/null && echo y || true").strip():
            return
        if not state:
            raise SystemExit(f"serve job {job} ended before the server was ready:\n" + oscar.ssh(f"tail -20 {log} || true"))
        print(f"  job {job}: {state.lower()}, loading...", flush=True)
        time.sleep(15)


def relay(job: int, port: int) -> None:
    alias = oscar.ssh_alias()
    socket = Path.home() / ".ssh" / f"lefinal-oscar-{alias}.sock"
    if subprocess.run(["ssh", "-S", str(socket), "-O", "check", alias], capture_output=True).returncode:
        subprocess.run(["ssh", "-M", "-N", "-f", "-o", "ControlPersist=1h", "-o", "ServerAliveInterval=30",
                        "-S", str(socket), alias], check=True)
    subprocess.run([sys.executable, str(TUNNEL), str(job), alias, "--port", str(port)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["start", "stop"])
    parser.add_argument("--checkpoint", default="promoted", help="ckpt id, 'promoted' (default) or 'base'")
    a = parser.parse_args()
    s, o = oscar.settings()["serve"], oscar.settings()["oscar"]
    if a.command == "stop":
        print(oscar.ssh("scancel --me --name=autotune-serve && echo stopped").strip())
        return
    oscar.sync_code()
    job = oscar.submit("serve.sbatch", job_name="autotune-serve", partition=s["partition"], time=s["time"],
                       constraint=oscar.settings()["train"]["gpu_constraint"],
                       env={"ROOT": o["root"], "MOLMO_ROOT": o["molmo_root"], "DEPLOYMENT": s["deployment"],
                            "CHECKPOINT": a.checkpoint})
    print(f"serve job {job} submitted (checkpoint {a.checkpoint}); waiting for the model to load")
    wait_ready(job, s["deployment"])
    print(f"ready. In another terminal:\n  VLA_ENDPOINT=tcp/127.0.0.1:{s['local_port']} "
          f"VLA_DEPLOYMENT={s['deployment']} .venv/bin/python -m autotune.deploy.laptop.run_robot --controller vla ...\n"
          "Relay open; Ctrl+C to close it (the job keeps running until stop or its time limit).", flush=True)
    relay(job, s["local_port"])


if __name__ == "__main__":
    main()
