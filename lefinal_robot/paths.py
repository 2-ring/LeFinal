"""Where things live, and the robot config. Data stays under data/ (gitignored)."""
import os
import tomllib
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
FOLLOWER_CALIBRATION_DIR = ROOT / "calibration" / "follower"
STAND_CALIBRATION = ROOT / "calibration" / "stand" / "stand_camera.json"
RUNS = ROOT / "data" / "runs"
SHARDS = ROOT / "data" / "shards"
CONFIG_ENV = ROOT / "config.env"


@cache
def robot_config() -> dict:
    return tomllib.loads((CONFIG_DIR / "robot.toml").read_text())


PROFILE = ROOT / robot_config()["station"]["profile"]


def station_trace_dirs() -> list[Path]:
    """Controller-trace folders of RUA stations this machine may be running (configured one first)."""
    candidates = [os.environ.get("RUA_WORK_DIR"), ROOT / robot_config()["station"]["work_dir"], "/tmp/rua-station"]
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
