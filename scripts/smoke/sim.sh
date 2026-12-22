#!/usr/bin/env bash
# Smoke flight of the simulation stack: one short route on GNSS only, with the stub route estimator.
# Takeoff, GNSS hold, mission upload, ROUTE for --cutoff simulation seconds, GNSS landing; then the
# outputs are checked and leftover simulator processes are reported.
#
# Usage: PX4_ROOT=DIR [PX4_BUILD=DIR] [XRCE_AGENT=EXE] scripts/smoke/sim.sh [OUTPUT_DIR] [--route KEY] [--cutoff S]
#   OUTPUT_DIR  new folder (default $REGAIN_RUNS/smoke/sim/<timestamp>)
#   --route     route key in configs/sim/routes.json (default KHU_R1)
#   --cutoff    ROUTE duration before landing, simulation seconds (default 90)
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
route=KHU_R1
cutoff=90
output=""
while [ $# -gt 0 ]; do
    case "$1" in
        --route) route="$2"; shift 2 ;;
        --cutoff) cutoff="$2"; shift 2 ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) output="$1"; shift ;;
    esac
done
source "$root/sim/launch/env.sh"
if [ -z "$output" ]; then
    runs="$(python3 -c 'from regain import paths; print(paths.runs())')"
    output="$runs/smoke/sim/$(date +%Y%m%d-%H%M%S)-$route"
fi
mkdir -p "$output"
echo "Smoke flight $route -> $output"

status=0
python3 "$root/sim/launch/launch_route.py" --route "$route" --mode recording \
    --run-dir "$output/runtime" --score-dir "$output/scoring" \
    --route-estimator "$root/sim/launch/stub_estimator.py" \
    --sensor-recorder "$root/sim/launch/record_truth.py" \
    --route-cutoff-s "$cutoff" --timeout-s 1800 > "$output/launch.log" 2>&1 || status=$?
echo "launcher exit status: $status (log: $output/launch.log)"

check=0
python3 - "$output" <<'EOF' || check=$?
import csv
import json
from pathlib import Path
import sys

from regain_sim.record_io import read_records

out = Path(sys.argv[1])
mission = out / "runtime/mission"
checks = {}
result = json.loads((mission / "mission_result.json").read_text())
events = list(read_records(mission / "native_mission_events.csv"))
phases = [e["state"] for e in events if e.get("event") == "state"]
checks["phases"] = all(p in phases for p in ("WARMUP", "TAKEOFF", "ROUTE_AUX_WARMUP", "ROUTE_HANDOVER", "ROUTE",
                                              "LAND_EV_WARMUP", "LAND_HANDOVER", "LAND", "DONE"))
checks["mission_uploaded"] = bool(result["mission_upload_accepted"])
checks["route_flown"] = (result["route_elapsed_sim_s"] or 0) > 0 and result["waypoints_completed"] > 0
checks["landed"] = result["final_state"] == "DONE" and any(
    e.get("event") == "touchdown_observed_while_armed" for e in events)
checks["seeds"] = all((mission / f"{k}_start_ekf2.json").is_file() for k in ("hold", "route"))
bias = (out / "scoring/gnss_bias.jsonl").read_text().splitlines()
checks["gnss_sent"] = sum(json.loads(line)["sent"] for line in bias) > 100
with (out / "scoring/ground_truth.csv").open() as stream:
    checks["ground_truth"] = sum(1 for _ in csv.reader(stream)) > 100
checks["estimator_hook"] = (out / "runtime/estimator_ready.json").is_file()
progress = list(read_records(mission / "native_progress.csv"))
checks["px4_mission_progress"] = any(r.get("mavpackettype") == "MISSION_ITEM_REACHED" for r in progress)
timeline = {}
for e in events:
    if e.get("event") == "state" and e["state"] not in timeline:
        timeline[e["state"]] = round(e["sim_time_s"], 1)
summary = dict(checks=checks, passed=all(checks.values()), phase_start_sim_s=timeline,
               waypoints=f"{result['waypoints_completed']}/{result['waypoints_total']}",
               route_elapsed_sim_s=result["route_elapsed_sim_s"], failure=result["failure"],
               elapsed_wall_s=round(result["elapsed_wall_s"], 1))
(out / "smoke_check.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
sys.exit(0 if summary["passed"] else 1)
EOF

# Anchored at the start of each command line so the shell that started this script never matches.
leftover="$(pgrep -af '^gz sim|^[^ ]*/bin/px4 |^[^ ]*MicroXRCEAgent |^[^ ]*parameter_bridge |^[^ ]*python3 [^ ]*/sim/(gnss|mission|launch)/' || true)"
if [ -n "$leftover" ]; then
    echo "Leftover simulator processes:"; echo "$leftover"; exit 1
fi
echo "No simulator processes left."
[ "$status" = 0 ] && [ "$check" = 0 ]
