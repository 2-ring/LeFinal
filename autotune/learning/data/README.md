# learning/data/ — runs to training data

clean (drop holds, resample to 30 Hz), label (sub-goal segments + verdicts, controller-tagged), export (LeRobot dataset in the MolmoAct2 format + train_norm.json), preview (episode video). A sync step that ships shards to Oscar is still to be written.

Runs on the laptop. Interface: `label(run)`, `export(runs, name, only_success, controllers=("astra",))` (writes manifest.json; resets never exported), or `python -m autotune.deploy.laptop.process_run`.

Output: <run>/clean/ and data/autotune/shards/<name>/.
