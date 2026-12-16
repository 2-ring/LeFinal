#!/usr/bin/env bash
# Start, stop or check the RUA station for the SO-101 follower and its cameras (settings: autotune/config/robot.toml).
#   bash autotune/deploy/laptop/station.sh start|stop|restart|status
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="$ROOT/.venv/bin/python"
RUA="$ROOT/.venv/bin/rua"
setting() { "$PY" -c "import tomllib,sys; c=tomllib.load(open('$ROOT/autotune/config/robot.toml','rb')); print(c[sys.argv[1]][sys.argv[2]])" "$1" "$2"; }
PROFILE="$ROOT/$(setting station profile)"
CONFIGURED="$(setting station work_dir)"; [[ "$CONFIGURED" = /* ]] || CONFIGURED="$ROOT/$CONFIGURED"
WORK="${RUA_WORK_DIR:-$CONFIGURED}"
STAND="$(setting cameras stand)"
WRIST="$(setting cameras wrist)"
WRIST_FPS="$(setting camera_settings wrist_fps)"
URL="$(setting station url)"

station_pid() { ps -eo pid,args | awk '$2 ~ /(^|\/)rua$/ && $3=="serve" {print $1}' | head -1; }

stop() {
  local pid; pid="$(station_pid)"
  [[ -z "$pid" ]] && { echo "station not running"; return; }
  kill -INT "$pid"
  for _ in $(seq 40); do kill -0 "$pid" 2>/dev/null || { echo "station stopped"; return; }; sleep 0.5; done
  echo "station did not stop (pid $pid)" >&2; return 1
}

status() {
  for camera in stand wrist; do "$RUA" status --camera "$camera" 2>&1 | grep -E "Camera|Arm" || true; done
  (cd "$ROOT" && "$PY" -m autotune.robot.robot)
}

start() {
  [[ -n "$(station_pid)" ]] && { echo "station already running"; status; return; }
  # RUA reads the LeRobot calibration from the HF cache; keep it identical to the team file.
  local id; id="$(sed -n 's/^calibration_ids = { arm = "\(.*\)" }/\1/p' "$PROFILE")"
  # The Mac station can use a dedicated calibration directory. Write to the same
  # location we pass to RUA, even when a cache override is already set.
  local home="${HF_LEROBOT_HOME:-${HF_HOME:-$HOME/.cache/huggingface}/lerobot}"
  export HF_LEROBOT_CALIBRATION="${HF_LEROBOT_CALIBRATION:-$home/calibration}"
  local cache="$HF_LEROBOT_CALIBRATION/robots/so_follower"
  mkdir -p "$cache" "$WORK"
  if [[ "$(uname -s)" == Darwin ]]; then
    local cameras
    cameras="$(PYTHONPATH="$ROOT/scripts" "$PY" "$ROOT/autotune/robot/station/macos.py" \
      "$PROFILE" "$WORK/so101-mac.toml")"
    read -r STAND WRIST <<< "$cameras"
    PROFILE="$WORK/so101-mac.toml"
  elif [[ -e "$WRIST" ]]; then
    python3 -I "$ROOT/autotune/robot/station/camera_interval.py" "$WRIST" "$WRIST_FPS" >/dev/null
  fi
  if ! cmp -s "$ROOT/calibration/follower/$id.json" "$cache/$id.json"; then
    cp "$ROOT/calibration/follower/$id.json" "$cache/$id.json"
  fi
  (cd "$WORK" && nohup "$RUA" serve --profile "$PROFILE" --local-only-no-remote-cameras \
     --camera stand="$STAND" --camera wrist="$WRIST" --work-directory "$WORK" > "$WORK/station.log" 2>&1 &)
  for _ in $(seq 60); do curl -s --max-time 1 "$URL/state" | grep -q measured_joints && break; sleep 0.5; done
  sleep 4
  grep -E "preflight failed|Caused by" -A1 "$WORK/station.log" | grep -v Camera || true
  status
}

case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) status ;;
  *) echo "usage: $0 start|stop|restart|status" >&2; exit 2 ;;
esac
