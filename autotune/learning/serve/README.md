# learning/serve/ — policy server (to be built)

Will serve MolmoAct2 checkpoints for the VLA controller and switch to a newly promoted checkpoint without restarting the robot side.

Runs on Oscar (GPU 1). Today the server is scripts/oscar/serve.sh; the client side reads config/vla.toml.
