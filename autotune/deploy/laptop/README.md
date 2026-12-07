# deploy/laptop

Entry points run on the laptop next to the robot: `station.sh` (RUA station start/stop/status),
`python -m autotune.deploy.laptop.run_robot` (one goal with astra, vla, or vla,astra), `python -m autotune.deploy.laptop.process_run` (clean + label,
preview, export to data/autotune/shards/). All use the repo's `.venv`.

On Oscar, driven from here: `python -m autotune.deploy.laptop.train setup|sync|submit|status` (background fine-tuning, see learning/train) and `python -m autotune.deploy.laptop.serve start|stop` (serve the promoted checkpoint and relay it for the VLA controller, see learning/serve).
