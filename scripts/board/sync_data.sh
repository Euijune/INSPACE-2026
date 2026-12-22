#!/usr/bin/env bash
# Run on the desktop: copy the part of the REGAIN dataset the Jetson board reads into the same path on the board.
#   maps/<region>/{dop,dsm}.tif.{data.npy,mask.npy,meta.json}   array-backed maps (regain/rasters.py)
#   weights/                                                    matcher weights and the LightGlue source
#   geovins/tiles/                                              GeoVINS tile geometry
# The board copy has the same layout as the desktop dataset; only these files are sent.
# Usage: scripts/board/sync_data.sh [--dry-run]
# Environment: REGAIN_DATA (desktop dataset, default /data/regain_dataset), REGAIN_BOARD (default xavier),
#   REGAIN_BOARD_DATA (board dataset, default /data/regain_dataset).
set -euo pipefail
data="${REGAIN_DATA:-/data/regain_dataset}"
board="${REGAIN_BOARD:-xavier}"
remote="${REGAIN_BOARD_DATA:-/data/regain_dataset}"
options=(-a --copy-links --info=stats1)
[[ "${1:-}" == --dry-run ]] && options+=(--dry-run)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$board" "mkdir -p '$remote'"
rsync "${options[@]}" --prune-empty-dirs \
    --include '/maps/' --include '/maps/*/' --include '/maps/*/*.tif.data.npy' --include '/maps/*/*.tif.mask.npy' \
    --include '/maps/*/*.tif.meta.json' --include '/weights/***' --include '/geovins/' --include '/geovins/tiles/***' \
    --include '/README.md' --exclude '*' \
    "$data/" "$board:$remote/"
echo "synced $data -> $board:$remote"
