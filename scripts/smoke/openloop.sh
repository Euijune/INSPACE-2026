#!/usr/bin/env bash
# Open-loop smoke test: replay the first part of one route with no inflation and with REGAIN,
# then print the packet outcomes, inflations and 2D RMSE of both runs.
# Usage: openloop.sh [ROUTE] [ROUTE_SECONDS] [DEVICE]   (defaults: KHU_R5 60 cuda)
# Needs $REGAIN_DATA linked (scripts/data_links/core.tsv), build/<arch>/bin/{native_regain,joint_init},
# and a Python with torch, OpenCV, SciPy and rasterio ($REGAIN_PYTHON, default python3).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
route=${1:-KHU_R5}
seconds=${2:-60}
device=${3:-cuda}
python=${REGAIN_PYTHON:-python3}
runs=${REGAIN_RUNS:-$HOME/regain_runs}
out="$runs/smoke/openloop_${route}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
for method in none REGAIN; do
    "$python" "$repo/drivers/openloop/replay.py" --route "$route" --method "$method" --delay 7411 \
        --route-seconds "$seconds" --device "$device" --score --out "$out/$method"
done
"$python" - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
print('run', out)
for method in ('none', 'REGAIN'):
    run = out / method
    init = json.loads((run / 'initialization.json').read_text())
    check = json.loads((run / 'exchange.json').read_text()).get('recorded_comparison') or {}
    score = json.loads((run / 'score.json').read_text())
    print('{:7s} initialized at {:.3f} s (exchange equals recording: {}) | accepted {} rejected {} missing {} '
          'inflations {} | longest gap {:.1f} s | 2D RMSE {:.2f} m'.format(
              method, init['completed_us'] / 1e6, check.get('passed'), score['accepted'], score['rejected'],
              score['missing'], score['inflations'], score['interval_longest_s'], score['rmse_2d_m']))
PY
