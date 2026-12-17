"""Where things live, and the robot config.

Code, config, deploy scripts, the stand calibration and licences live in autotune/; runtime
data goes to data/autotune/ (gitignored): runs/, shards/, rua-station/, calibration/.
"""
import os
import tomllib
from functools import cache
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent          # LeFinal/autotune
ROOT = PACKAGE.parent                              # LeFinal (team repo root)
CONFIG_DIR = PACKAGE / "config"
STAND_CALIBRATION = PACKAGE / "calibration" / "stand" / "stand_camera.json"
FOLLOWER_CALIBRATION_DIR = ROOT / "calibration" / "follower"   # the team's arm calibration
DATA = ROOT / "data" / "autotune"
RUNS = DATA / "runs"
SHARDS = DATA / "shards"
CALIBRATION_RUNS = DATA / "calibration"
CONFIG_ENV = ROOT / "config.env"                   # team-local, gitignored; holds OPENAI_API_KEY


@cache
def robot_config() -> dict:
    return tomllib.loads((CONFIG_DIR / "robot.toml").read_text())


PROFILE = ROOT / robot_config()["station"]["profile"]


def station_trace_dirs() -> list[Path]:
    """Controller-trace folders of RUA stations this machine may be running (configured one first)."""
    # RUA also writes here when launched directly from the checkout.
    candidates = [os.environ.get("RUA_WORK_DIR"), ROOT / robot_config()["station"]["work_dir"], "/tmp/rua-station", ROOT]
    paths = [(Path(c) / "traces" / "controller").resolve() for c in candidates if c]
    return [p for p in dict.fromkeys(paths) if p.is_dir()]


def openai_api_key() -> str | None:
    """OPENAI_API_KEY from the environment, else from the local (gitignored) config.env."""
    if key := os.environ.get("OPENAI_API_KEY"):
        return key
    if CONFIG_ENV.exists():
        for line in CONFIG_ENV.read_text().splitlines():
            if line.startswith("OPENAI_API_KEY="):
                return line.split("=", 1)[1].strip().strip("'\"") or None
    return None
