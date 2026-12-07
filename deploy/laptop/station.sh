#!/usr/bin/env bash
# Laptop entry point for the RUA station: start|stop|restart|status (see lefinal_robot/robot/station).
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/lefinal_robot/robot/station/station.sh" "$@"
