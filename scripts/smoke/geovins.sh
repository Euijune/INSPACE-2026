#!/usr/bin/env bash
# GeoVINS† smoke test.
#   1. native_geovins is built and runs with the REGAIN map-packet inflation off by default;
#   2. filter replay of one recorded flight (GeoVINS† + reprojection) with the inflation off and on: the map-packet
#      decisions and inflations of both runs;
#   3. with --flight: one KHU R1 closed-loop flight (GeoVINS† + reprojection + REGAIN) cut after 120 s of ROUTE
#      (needs the simulator environment of sim/launch/launch_route.py and the board prepared by geovins/deploy.sh).
# Usage: scripts/smoke/geovins.sh [--flight] [RECORDED_FLIGHT]
#   RECORDED_FLIGHT  a recorded flight folder (default $REGAIN_DATA/geovins/flights/reprojection/KHU_R3-1-1)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
flight=0
[[ "${1:-}" == --flight ]] && { flight=1; shift; }
data=${REGAIN_DATA:-$HOME/regain_dataset}
runs=${REGAIN_RUNS:-$HOME/regain_runs}
record=${1:-$data/geovins/flights/reprojection/KHU_R3-1-1}
python=${REGAIN_PYTHON:-python3}
binary="$repo/build/$(uname -m)/bin/native_geovins"
out="$runs/smoke/geovins_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
[[ -x "$binary" ]] || { echo "native_geovins not built: native/geovins_filter/build.sh OPENVINS_SOURCE" >&2; exit 1; }

# 1. default off: no trace, no inflation in the DONE line
session=$("$python" -c 'import sys; sys.path.insert(0, sys.argv[1]); from geovins.replay import find_session; print(find_session(sys.argv[2]))' "$repo" "$record")
mkdir -p "$out/default"
cp "$session/native_config.txt" "$out/default/"
read -ra argv < <("$python" -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))[4:]))' "$session/native_argv.json")
env -u GEOVINS_REGAIN_INFLATION -u GEOVINS_PACKET_TRACE "$binary" "$out/default" "$session/init" \
    "$out/default/native_states.csv" "${argv[@]}" < "$session/native_input.log" > "$out/default/native.stdout" 2>/dev/null
grep -q 'regain_inflation=0 regain_expansions=0' "$out/default/native.stdout"
[[ ! -e "$out/default/regain_map_packets.csv" ]]
echo "default: inflation off, no packet trace"

# 2. inflation off and on with identical inputs
window=$("$python" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["route_started_sim_s"], d["route_finished_sim_s"])' \
    "$record/runtime/mission/mission_result.json")
"$python" "$repo/geovins/replay.py" "$record" "$out/replay" --inflation both \
    --truth "$record/scoring/ground_truth.csv" --window-s $window

# 3. closed-loop flight
if (( flight )); then
    source "$repo/sim/launch/env.sh"
    python3 "$repo/geovins/fly.py" --route KHU_R1 --configuration reprojection_regain --route-cutoff-s 120 \
        --out "$out/flight" > "$out/flight.log" 2>&1 || true
    python3 - "$out/flight/score.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print('flight: final', s['final_state'], 'failure', s['failure'], 'init_s', s.get('initialization_time_s'),
      'route_s', s.get('route_duration_s'), 'tracking', s.get('route_tracking'),
      'rmse2d', (s.get('route_position') or {}).get('rmse_2d_m'), 'board left', s['processes'].get('board_left'))
PY
fi
echo "smoke outputs in $out"
