#!/usr/bin/env bash
# AerialVL smoke test: replay the first part of one TD record at 1x with REGAIN and print the result.
# Usage: td.sh [RECORD] [SECONDS] [METHOD] [DEVICE]   (defaults: td07 90 REGAIN cuda)
# Needs $REGAIN_DATA/aerialvl/<record>/{bundle,export} and the same builds as the open-loop replay.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
record=${1:-td07}
seconds=${2:-90}
method=${3:-REGAIN}
device=${4:-cuda}
python=${REGAIN_PYTHON:-python3}
runs=${REGAIN_RUNS:-$HOME/regain_runs}
out="$runs/smoke/td_${record}_${method}_$(date +%Y%m%d_%H%M%S)"
"$python" "$repo/drivers/td/replay.py" --record "$record" --check --method "$method" --out "$out"
"$python" "$repo/drivers/td/replay.py" --record "$record" --method "$method" --seconds "$seconds" \
    --device "$device" --score --out "$out"
"$python" - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
summary = json.loads((out / 'summary.json').read_text())
score = json.loads((out / 'score.json').read_text())
init = summary['initialization']
print('run', out)
print('initialized at {:.2f} s after the first frame | processed/dropped frames {}/{} | accepted {} rejected {} '
      'missing {} | longest gap {:.1f} s | 2D RMSE vs GNSS {:.2f} m'.format(
          score['init_time_s'], summary['delivered_images'] - summary['dropped_images'], summary['dropped_images'],
          score['accepted'], score['rejected'], score['missing'], score['interval_longest_s'], score['rmse_2d_m']))
PY
