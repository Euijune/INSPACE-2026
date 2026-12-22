#!/usr/bin/env bash
# Closed-loop comparison of three GeoVINS† configurations on the three KHU routes (one flight each, 9 flights):
#   geovins (GeoVINS†), reprojection_regain (+ reprojection + REGAIN, SuperPoint + LightGlue),
#   reprojection_regain_aliked (+ reprojection + REGAIN, ALIKED-N16 + LightGlue).
# The configuration order rotates per route. Flights run one at a time (Gazebo lock on the desktop, board lock on the
# Xavier); a failed flight is kept and the campaign goes on. At the end a table of every flight is printed and written
# to OUT/summary.csv.
#
# Before running: the board is prepared (REGAIN_BOARD_ROOT=... geovins/deploy.sh) and its GUI is off
# (sudo systemctl isolate multi-user.target on the board); the script refuses to start while the GUI is on.
# Usage: PX4_ROOT=DIR XRCE_AGENT=EXE REGAIN_BOARD_ROOT=DIR scripts/campaigns/geovins_khu_compare.sh [OUT]
#   OUT  new folder (default runs/geovins_khu_compare/<time>)
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
: "${PX4_ROOT:?set PX4_ROOT}" "${XRCE_AGENT:?set XRCE_AGENT}" "${REGAIN_BOARD_ROOT:?set REGAIN_BOARD_ROOT}"
board="${REGAIN_BOARD:-xavier}"
out="${1:-$root/runs/geovins_khu_compare/$(date +%Y%m%d-%H%M%S)}"
if [ "$(ssh -T -o BatchMode=yes -o ConnectTimeout=8 "$board" 'systemctl is-active graphical.target' || true)" = active ]; then
    echo "the board GUI is on; turn it off first (sudo systemctl isolate multi-user.target)" >&2
    exit 1
fi
mkdir -p "$out"
source "$root/sim/launch/env.sh"
export PX4_ROOT XRCE_AGENT REGAIN_BOARD_ROOT REGAIN_RUNS="${REGAIN_RUNS:-$root/runs}"
configurations=(geovins reprojection_regain reprojection_regain_aliked)
routes=(KHU_R1 KHU_R2 KHU_R3)
for r in "${!routes[@]}"; do
    route="${routes[$r]}"
    for c in 0 1 2; do
        configuration="${configurations[$(( (c + r) % 3 ))]}"
        flight="$out/$route/$configuration"
        echo "$(date +%T) $route $configuration -> $flight"
        python3 "$root/geovins/fly.py" --route "$route" --configuration "$configuration" --out "$flight" \
            --board-root "$REGAIN_BOARD_ROOT" > "$out/$route-$configuration.log" 2>&1 \
            || echo "  flight exit status $? (kept; see $out/$route-$configuration.log)"
    done
done
python3 - "$out" <<'PY'
import csv, json, sys
from pathlib import Path
out = Path(sys.argv[1])
names = {}
rows = []
for score in sorted(out.glob('*/*/score.json')):
    s = json.loads(score.read_text())
    e = s.get('route_position') or {}
    rows.append(dict(route=names.get(s.get('route'), s.get('route')), configuration=s.get('configuration'),
                     rmse_2d_m=e.get('rmse_2d_m'), rmse_3d_m=e.get('rmse_3d_m'), mean_up_error_m=e.get('mean_up_error_m'),
                     rmse_up_m=e.get('rmse_up_m'), launcher_exit=s.get('launcher_exit')))
with (out / 'summary.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['route'])
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(row)
PY
