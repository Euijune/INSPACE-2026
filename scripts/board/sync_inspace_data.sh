#!/usr/bin/env bash
# Run on the desktop: copy the array form of the INSPACE-only maps (scripts/data/inspace_maps.py) to the board's
# INSPACE_DATA (default <board repository>/data; deploy.sh leaves that folder alone).
#   maps/<region>/*.tif.{data.npy,mask.npy,meta.json}, maps/README.md
# Usage: scripts/board/sync_inspace_data.sh [--dry-run]
# Environment: INSPACE_DATA (desktop, default <repository>/data), REGAIN_BOARD (default xavier),
#   REGAIN_BOARD_ROOT (board repository, default ~/REGAIN; INSPACE: ~/INSPACE-2026).
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
data="${INSPACE_DATA:-$root/data}"
board="${REGAIN_BOARD:-xavier}"
remote="${REGAIN_BOARD_ROOT:-~/REGAIN}/data"
options=(-a --copy-links --info=stats1)
[[ "${1:-}" == --dry-run ]] && options+=(--dry-run)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$board" "mkdir -p $remote"
rsync "${options[@]}" --prune-empty-dirs \
    --include '/maps/' --include '/maps/*/' --include '/maps/*/*.tif.data.npy' --include '/maps/*/*.tif.mask.npy' \
    --include '/maps/*/*.tif.meta.json' --include '/maps/README.md' --exclude '*' \
    "$data/" "$board:$remote/"
echo "synced $data -> $board:$remote"
