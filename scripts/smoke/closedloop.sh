#!/usr/bin/env bash
# Closed-loop smoke flight: one route with the REGAIN estimator on the Jetson Xavier NX.
#
# 1. deploys the repository to the board (scripts/board/deploy.sh; skipped with --no-deploy),
# 2. checks the board installation (drivers/closedloop/board/check.py: imports, native binaries, CUDA, ALIKED op),
# 3. flies the route in closed loop (drivers/closedloop/fly.py): GNSS takeoff and hold, joint initialization on
#    the board, handover to external vision, ROUTE on the board estimate, GNSS landing,
# 4. prints the score (initialization, handover, packet outcomes, 2D RMSE over ROUTE, latency) and checks that no
#    simulator process on the desktop and no flight process on the board is left.
#
# Usage: PX4_ROOT=DIR [PX4_BUILD=DIR] [XRCE_AGENT=EXE] [REGAIN_BOARD=TARGET] [REGAIN_BOARD_SSH_OPTIONS=...] \
#          scripts/smoke/closedloop.sh [OUTPUT_DIR] [--route KEY] [--method M] [--cutoff S] [--no-deploy]
#   OUTPUT_DIR  new folder (default $REGAIN_RUNS/smoke/closedloop/<time>-<route>-<method>)
#   --route     route key in configs/sim/routes.json (default KHU_R1, the full route takes about 2 minutes)
#   --method    comparison method (default REGAIN)
#   --cutoff    end ROUTE after this many simulation seconds (default: fly the whole route)
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
route=KHU_R1
method=REGAIN
cutoff=""
deploy=1
output=""
while [ $# -gt 0 ]; do
    case "$1" in
        --route) route="$2"; shift 2 ;;
        --method) method="$2"; shift 2 ;;
        --cutoff) cutoff="$2"; shift 2 ;;
        --no-deploy) deploy=0; shift ;;
        -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
        *) output="$1"; shift ;;
    esac
done
source "$root/sim/launch/env.sh"
board="${REGAIN_BOARD:-xavier}"
read -ra board_ssh <<< "ssh -T -o BatchMode=yes -o ConnectTimeout=8 ${REGAIN_BOARD_SSH_OPTIONS:-} $board"
board_root="${REGAIN_BOARD_ROOT:-~/REGAIN}"
if [ -z "$output" ]; then
    runs="$(python3 -c 'from regain import paths; print(paths.runs())')"
    output="$runs/smoke/closedloop/$(date +%Y%m%d-%H%M%S)-$route-$method"
fi
mkdir -p "$(dirname "$output")"
echo "Closed-loop smoke flight $route ($method) -> $output"

if [ "$deploy" = 1 ]; then
    "$root/scripts/board/deploy.sh" > /dev/null
fi
check_log="$(mktemp)"
if ! "${board_ssh[@]}" "cd $board_root && source scripts/board/env.sh && flock -w 900 \"\$REGAIN_BOARD_LOCK\" \"\$REGAIN_BOARD_PYTHON\" -B drivers/closedloop/board/check.py" > "$check_log" 2>&1; then
    cat "$check_log"; rm -f "$check_log"
    echo "board check failed" >&2
    exit 1
fi
rm -f "$check_log"
echo "board check passed"

status=0
fly=(python3 "$root/drivers/closedloop/fly.py" --route "$route" --method "$method" --out "$output")
[ -n "$cutoff" ] && fly+=(--route-cutoff-s "$cutoff")
"${fly[@]}" > /dev/null || status=$?
echo "flight exit status: $status (launcher log: $output/launch.log)"

check=0
python3 - "$output" "$cutoff" <<'EOF' || check=$?
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
cutoff = bool(sys.argv[2])
score = json.loads((out / "score.json").read_text())
error = score.get("route_error") or {}
outcomes = score.get("outcomes") or {}
init = score.get("initialization") or {}
processes = score.get("processes") or {}
checks = dict(
    initialized=bool(init.get("completed")),
    handover=bool((score.get("handover") or {}).get("ev_fused_sim_s")),
    route_flown=(score.get("route_elapsed_sim_s") or 0) > 0,
    landed=score.get("final_state") == "DONE",
    mission_passed=bool(score.get("passed")) or (cutoff and score.get("failure") is None),
    tracking_updates=sum((outcomes.get("tracking") or {}).values()) > 0,
    route_error_scored=bool(error.get("samples")),
    board_host_exit_0=processes.get("board_exit_status") == 0,
    board_session_clean=not processes.get("board_session_leftover"),
)
summary = dict(checks=checks, passed=all(checks.values()), route=score.get("route"), method=score.get("method"),
               waypoints=score.get("waypoints"), failure=score.get("failure"),
               initialization_from_hold_s=init.get("completion_from_hold_s"),
               handover=score.get("handover"), outcomes=outcomes, route_error=error,
               end_to_end_latency_ms=score.get("end_to_end_latency_ms"))
(out / "smoke_check.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
sys.exit(0 if summary["passed"] else 1)
EOF

leftover="$(pgrep -af '^gz sim|^[^ ]*/bin/px4 |^[^ ]*MicroXRCEAgent |^[^ ]*parameter_bridge |^[^ ]*python3 [^ ]*/(sim/(gnss|mission|launch)|drivers/closedloop)/' || true)"
board_left="$("${board_ssh[@]}" 'pgrep -af "[d]rivers/closedloop/board/host.py|[n]ative_regain|[j]oint_init" || true')"
if [ -n "$leftover" ]; then
    echo "Leftover desktop processes:"; echo "$leftover"; check=1
fi
if [ -n "$board_left" ]; then
    echo "Leftover board processes:"; echo "$board_left"; check=1
fi
[ -z "$leftover$board_left" ] && echo "No simulator or board flight processes left."
[ "$status" = 0 ] && [ "$check" = 0 ]
