#!/usr/bin/env bash
# Copy this repository to the Jetson board (rsync to $REGAIN_BOARD:$REGAIN_BOARD_ROOT, default
# xavier:~/REGAIN). Build outputs (build/), run outputs (runs/), the board lock and version-control
# files are never sent; nothing on the board is deleted unless --delete is given (and then only files of the
# repository tree that no longer exist here, never build/ or runs/).
#
# Usage: scripts/board/deploy.sh [--dry-run] [--delete]
# Environment: REGAIN_BOARD (ssh target or ~/.ssh/config alias), REGAIN_BOARD_ROOT,
#              REGAIN_BOARD_SSH_OPTIONS (extra ssh options, e.g. "-o HostKeyAlias=NAME -i KEY").
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
board="${REGAIN_BOARD:-xavier}"
remote="${REGAIN_BOARD_ROOT:-~/REGAIN}"
options=(-a --itemize-changes)
for argument in "$@"; do
    case "$argument" in
        --dry-run) options+=(--dry-run) ;;
        --delete) options+=(--delete) ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "unknown option $argument" >&2; exit 2 ;;
    esac
done
ssh_command="ssh -T -o BatchMode=yes -o ConnectTimeout=8 ${REGAIN_BOARD_SSH_OPTIONS:-}"
rsync "${options[@]}" -e "$ssh_command" \
    --exclude '/.git/' --exclude '/build/' --exclude '/runs/' --exclude '/data' --exclude '/.board.lock' \
    --exclude '__pycache__/' --exclude '*.pyc' --exclude '.pytest_cache/' --exclude '*.egg-info/' \
    "$root/" "$board:$remote/"
echo "deployed $root to $board:$remote"
