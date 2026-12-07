# learning/serve/ — serving a checkpoint  [Oscar GPU 1, relayed to the laptop]

Serves the promoted checkpoint (or a named one, or base MolmoAct2) as deployment
`[serve] deployment` in `config/train.toml`, for autotune's VLA controller.

- Job: `deploy/oscar/serve.sbatch` (lerobot-policy-server, one checkpoint per process).
- Entry point: `python -m autotune.deploy.laptop.serve start|stop` submits the job, waits for the
  model to load (~3-4 min), and relays it to `127.0.0.1:[serve] local_port` via `scripts/oscar/tunnel.py`.
- Controller: `VLA_ENDPOINT=tcp/127.0.0.1:<local_port> VLA_DEPLOYMENT=<deployment>` (see config/vla.toml).
- Swap = stop + start: the server cannot reload weights in place.
