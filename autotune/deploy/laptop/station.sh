#!/usr/bin/env bash
# Laptop entry point for the RUA station: start|stop|restart|status (see autotune/robot/station).
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/autotune/robot/station/station.sh" "$@"
