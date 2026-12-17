#!/bin/bash
# Only the media companion and its capture workers need the AVFoundation observer.
set -eu
export DYLD_INSERT_LIBRARIES="${LEFINAL_FPS_LIBRARY:?}"
exec "${LEFINAL_MEDIA:?}" "$@"
