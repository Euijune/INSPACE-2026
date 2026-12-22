#!/usr/bin/env bash
# Copy the GeoVINS† board code to the Jetson Xavier NX and prepare it (run on the desktop).
#   1. rsync regain/, geovins/, drivers/closedloop/link.py, native/ and configs/ to $REGAIN_BOARD_ROOT (no deletion);
#   2. run geovins/board/setup.sh on the board (native_geovins build under the board lock).
# The board data comes from scripts/board/sync_data.sh.
# Usage: geovins/deploy.sh [--no-build]
# Environment: REGAIN_BOARD (ssh target, default xavier), REGAIN_BOARD_ROOT (default ~/REGAIN).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
board=${REGAIN_BOARD:-xavier}
root=${REGAIN_BOARD_ROOT:-'~/REGAIN'}
ssh_options=(-o BatchMode=yes -o ConnectTimeout=10)
ssh "${ssh_options[@]}" "$board" "mkdir -p $root/drivers/closedloop"
rsync -a --exclude __pycache__ --exclude '*.pyc' -e "ssh ${ssh_options[*]}" \
    "$repo/regain" "$repo/geovins" "$repo/native" "$repo/configs" "$board:$root/"
rsync -a -e "ssh ${ssh_options[*]}" "$repo/drivers/closedloop/link.py" "$board:$root/drivers/closedloop/"
ssh "${ssh_options[@]}" "$board" "cd $root && geovins/board/setup.sh ${1:-}"
