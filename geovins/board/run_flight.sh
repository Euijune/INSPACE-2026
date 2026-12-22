#!/usr/bin/env bash
# Board side of one closed-loop GeoVINS† flight (called over ssh by geovins/relay.py).
# Usage: run_flight.sh FLIGHT_JSON OUT_DIR WALL_LIMIT_S
# Takes the board lock (~/REGAIN/.board.lock), sets the JetPack runtime environment and runs geovins/board_flight.py
# under a wall-clock limit. OUT_DIR gets platform.txt, flight.log, exit_status and the host outputs (run/).
# The flights of the thesis ran with the desktop GUI off (systemctl isolate multi-user.target, needs sudo); this script
# only records the GUI state.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
flight=$1; out=$2; limit=$3
[[ "$limit" =~ ^[0-9]+$ ]]
runtime=${REGAIN_BOARD_RUNTIME:-$HOME/h56_geovins_msckf/runtime}
python=${REGAIN_BOARD_PYTHON:-$runtime/env36/bin/python}
prefix="$runtime/prefix/usr"
exec 9>"$repo/.board.lock"
flock -w 60 9
mkdir -p "$out"
export REGAIN_DATA="${REGAIN_DATA:-$HOME/regain_dataset}"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_CORETYPE=ARMV8 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export LD_LIBRARY_PATH="$prefix/lib:$prefix/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"
{
    date -u; uname -a; head -n 1 /etc/nv_tegra_release 2>/dev/null || true; nvpmodel -q 2>/dev/null | head -n 3 || true
    printf 'graphical.target=%s\n' "$(systemctl is-active graphical.target 2>/dev/null || true)"; free -m
    md5sum "$repo/build/$(uname -m)/bin/native_geovins" "$repo/build/$(uname -m)/bin/joint_init"
} > "$out/platform.txt"
status=0
timeout --kill-after=15s "${limit}s" "$python" -B "$repo/geovins/board_flight.py" --flight "$flight" --out "$out/run" \
    > "$out/flight.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$out/exit_status"
exit "$status"
