"""Where things live. Data stays under data/ (gitignored)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "rua" / "so101.toml"
FOLLOWER_CALIBRATION_DIR = ROOT / "calibration" / "follower"
STAND_CALIBRATION = ROOT / "calibration" / "stand" / "stand_camera.json"
RUNS = ROOT / "data" / "robot_runs"
DATASETS = ROOT / "data" / "robot_datasets"
CONFIG_ENV = ROOT / "config.env"


def station_trace_dirs() -> list[Path]:
    """Controller-trace folders of RUA stations this machine may be running (newest setup first)."""
    candidates = [os.environ.get("RUA_WORK_DIR"), ROOT / "data" / "rua-station", "/tmp/rua-station"]
    return [Path(c) / "traces" / "controller" for c in candidates if c and (Path(c) / "traces" / "controller").exists()]


def openai_api_key() -> str | None:
    """OPENAI_API_KEY from the environment, else from the local (gitignored) config.env."""
    if key := os.environ.get("OPENAI_API_KEY"):
        return key
    if CONFIG_ENV.exists():
        for line in CONFIG_ENV.read_text().splitlines():
            if line.startswith("OPENAI_API_KEY="):
                return line.split("=", 1)[1].strip().strip("'\"") or None
    return None
