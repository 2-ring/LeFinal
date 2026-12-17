"""Check a prepared external demonstration set before submitting a human FT job."""
import argparse
import json
from pathlib import Path

# Counts in section 3.1 are collected demonstrations, before the LeRobot split.
RECIPES = {"FT-1": (20, "setup2"), "FT-2": (20, "molmo_diverse_demos"),
           "FT-3": (48, "molmo_diverse_demos")}


def validate(method, root):
    expected, tag = RECIPES[method]
    info = json.loads((root / "meta/info.json").read_text())
    if info["total_episodes"] != expected:
        raise ValueError(f"{method} requires {expected} demonstrations, found {info['total_episodes']}. "
                         "Confirm the selection and regenerate the export. Do not truncate it.")
    if info["fps"] != 30:
        raise ValueError("Expected 30 Hz demonstrations")
    features = info["features"]
    for key, shape in (("observation.state", [6]), ("action", [6]),
                       ("observation.images.cam0", [224, 224, 3]), ("observation.images.cam1", [224, 224, 3])):
        if features[key]["shape"] != shape:
            raise ValueError(f"Unexpected shape for {key}")
    norm = json.loads((root / "train_norm.json").read_text())["metadata_by_tag"][tag]
    if not {"state_stats", "action_stats"} <= norm.keys():
        raise ValueError("Missing normalization statistics")
    if not any((root / "data").rglob("*.parquet")):
        raise FileNotFoundError("Missing episode files. Metadata alone cannot train a model.")
    return tag


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=RECIPES)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(validate(args.method, args.root))
