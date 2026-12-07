#!/usr/bin/env bash
# Start, stop or check the RUA station for the SO-101 follower and its two cameras.
#   bash rua/station.sh start|stop|restart|status
# Env overrides: RUA_STAND_CAMERA, RUA_WRIST_CAMERA, RUA_WORK_DIR, RUA_WRIST_FPS.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUA="$ROOT/.venv/bin/rua"
PROFILE="$ROOT/rua/so101.toml"
WORK="${RUA_WORK_DIR:-$ROOT/data/rua-station}"
STAND="${RUA_STAND_CAMERA:-/dev/v4l/by-id/usb-icSpring_icspring_camera_202404160005-video-index0}"
WRIST="${RUA_WRIST_CAMERA:-/dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0}"
URL="http://127.0.0.1:8792"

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
}

start() {
  [[ -n "$(station_pid)" ]] && { echo "station already running"; status; return; }
  # RUA reads the LeRobot calibration from the HF cache; keep it identical to the team file.
  local id; id="$(sed -n 's/^calibration_ids = { arm = "\(.*\)" }/\1/p' "$PROFILE")"
  local cache="$HOME/.cache/huggingface/lerobot/calibration/robots/so_follower"
  mkdir -p "$cache" "$WORK"
  cp "$ROOT/calibration/follower/$id.json" "$cache/$id.json"
  [[ -e "$WRIST" ]] && python3 -I "$ROOT/rua/camera_interval.py" "$WRIST" "${RUA_WRIST_FPS:-15}" >/dev/null
  (cd "$WORK" && nohup "$RUA" serve --profile "$PROFILE" --local-only-no-remote-cameras \
     --camera stand="$STAND" --camera wrist="$WRIST" --work-directory "$WORK" > "$WORK/station.log" 2>&1 &)
  for _ in $(seq 60); do curl -s --max-time 1 "$URL/state" | grep -q measured_joints && break; sleep 0.5; done
  sleep 4
  status
  grep -E "preflight failed|Caused by" -A1 "$WORK/station.log" | grep -v Camera || true
}

case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) status ;;
  *) echo "usage: $0 start|stop|restart|status" >&2; exit 2 ;;
esac
