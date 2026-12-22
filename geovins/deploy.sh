#!/usr/bin/env bash
# Copy the GeoVINS† board code to the Jetson Xavier NX and prepare it (run on the desktop).
#   1. rsync regain/, geovins/, drivers/closedloop/link.py, native/ and configs/ to $REGAIN_BOARD_ROOT (no deletion);
#   2. copy the tile geometries of $REGAIN_DATA/geovins/tiles to <board root>/build/data/geovins/tiles;
#   3. run geovins/board/setup.sh on the board (data links, native_geovins build under the board lock).
# Usage: geovins/deploy.sh [--no-build]
# Environment: REGAIN_BOARD (ssh target, default xavier), REGAIN_BOARD_ROOT (default ~/REGAIN).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
board=${REGAIN_BOARD:-xavier}
root=${REGAIN_BOARD_ROOT:-'~/REGAIN'}
data=${REGAIN_DATA:-/data/regain_dataset}
ssh_options=(-o BatchMode=yes -o ConnectTimeout=10)
ssh "${ssh_options[@]}" "$board" "mkdir -p $root/drivers/closedloop $root/build/data/geovins/tiles"
rsync -a --exclude __pycache__ --exclude '*.pyc' -e "ssh ${ssh_options[*]}" \
    "$repo/regain" "$repo/geovins" "$repo/native" "$repo/configs" "$board:$root/"
rsync -a -e "ssh ${ssh_options[*]}" "$repo/drivers/closedloop/link.py" "$board:$root/drivers/closedloop/"
if [[ -d "$data/geovins/tiles" ]]; then
    rsync -aL -e "ssh ${ssh_options[*]}" "$data/geovins/tiles/" "$board:$root/build/data/geovins/tiles/"
fi
ssh "${ssh_options[@]}" "$board" "cd $root && geovins/board/setup.sh ${1:-}"
