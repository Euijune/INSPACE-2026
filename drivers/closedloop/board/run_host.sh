#!/usr/bin/env bash
# Board side of one closed-loop flight: run host.py under the board lock, in its own session with a wall-clock
# limit, then report and stop any process of that session that is still alive.
#
# Usage (on the board): run_host.sh RUN_FOLDER [WALL_LIMIT_S] [LOCK_WAIT_S] [DEVICE]
#   RUN_FOLDER   folder with flight.json from the desktop relay (relative to $REGAIN_RUNS or absolute);
#                the host writes RUN_FOLDER/host/, this script RUN_FOLDER/exit_status and RUN_FOLDER/leftover.txt
#   WALL_LIMIT_S wall-clock limit of the host (default 4500)
#   LOCK_WAIT_S  how long to wait for the board lock (default 30)
#   DEVICE       torch device of the matchers (default cuda)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$here/../../../scripts/board/env.sh"
run="${1:?usage: run_host.sh RUN_FOLDER [WALL_LIMIT_S] [LOCK_WAIT_S] [DEVICE]}"
[[ "$run" == /* ]] || run="$REGAIN_RUNS/$run"
limit="${2:-4500}"
lock_wait="${3:-30}"
device="${4:-cuda}"
[[ "$limit" =~ ^[1-9][0-9]*$ && "$lock_wait" =~ ^[0-9]+$ && -f "$run/flight.json" ]]

exec 9>>"$REGAIN_BOARD_LOCK"
if ! flock -w "$lock_wait" 9; then
    echo "board busy: $REGAIN_BOARD_LOCK is held by another job" >&2
    exit 75
fi
cd "$REGAIN_ROOT"
status=0
setsid timeout --kill-after=15s "${limit}s" "$REGAIN_BOARD_PYTHON" -u -B "$here/host.py" \
    --flight "$run/flight.json" --out "$run/host" --device "$device" &
leader=$!
wait "$leader" || status=$?
printf '%s\n' "$status" > "$run/exit_status"
sleep 1
leftover="$(pgrep -g "$leader" -a || true)"
printf '%s' "$leftover" > "$run/leftover.txt"
if [[ -n "$leftover" ]]; then
    echo "LEFTOVER processes of the host session:" >&2
    echo "$leftover" >&2
    pkill -TERM -g "$leader" || true
    sleep 3
    pkill -KILL -g "$leader" || true
fi
exit "$status"
