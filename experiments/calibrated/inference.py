"""Inspect the calibrated checkpoint log or replay its inputs through a LeRobot server."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import monotonic



def summary(log):
    rows = log["recorded_inputs"]
    if not rows or any(row["shape"] != [30, 6] for row in rows):
        raise ValueError("Expected chunks of 30 actions with six coordinates")
    rejected = sum(row["problem"] is not None for row in rows)
    print(f"Step {log['step']}, {len(rows)} recorded inputs, {rejected} rejected chunks")
    print(f"Largest initial joint jump: {max(row['jump_deg'] for row in rows):.2f} degrees")


def replay(log, shards, endpoint):
    import cv2
    import numpy as np
    import pyarrow.parquet as pq
    from autotune.policies.vla.client import MolmoClient
    from autotune.policies.vla.controller import VLAConfig
    from autotune.policies.vla.safety import safe_steps
    from autotune.robot.units import Units

    cfg = replace(VLAConfig.load(), deployment=log["deployment"], endpoint=endpoint)
    units = Units.load()
    client = MolmoClient(cfg)
    try:
        if client.artifact_identity != log["artifact"]:
            raise ValueError("Server is not serving the recorded checkpoint")
        results = []
        for row in log["recorded_inputs"]:
            table = pq.read_table(shards / row["shard"] / "data")
            i = row["frame"]
            state = np.asarray(table["observation.state"][i].as_py(), dtype=np.float32)
            features = {"observation.state": state}
            for key in ("observation.images.cam0", "observation.images.cam1"):
                raw = table[key][i].as_py()["bytes"]
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                features[key] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            actions = client.chunk(features, row["task"], monotonic())
            if actions.shape != (30, 6) or not np.isfinite(actions).all():
                raise ValueError("Malformed action chunk")
            _, jump, problem = safe_steps(actions, state, cfg, units=units)
            results.append(dict(shape=list(actions.shape), jump_deg=jump, problem=problem))
        return dict(step=log["step"], recorded_inputs=results)
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="External inference log from the checkpoint evaluation")
    parser.add_argument("--shards", type=Path, help="Replay original camera and state inputs on a running server")
    parser.add_argument("--endpoint", help="Override the server endpoint recorded in the log")
    args = parser.parse_args()
    recorded = json.loads(args.log.read_text())
    summary(replay(recorded, args.shards, args.endpoint or recorded["endpoint"]) if args.shards else recorded)
