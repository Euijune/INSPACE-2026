#!/usr/bin/env bash
# Prepare the Jetson Xavier NX for GeoVINS† flights (run on the board, inside ~/REGAIN): build
# build/aarch64/bin/native_geovins under the board lock (JetPack 4.6 Boost 1.65 from the runtime prefix).
# The board data (maps, SuperPoint/LightGlue weights, tile geometry) comes from scripts/board/sync_data.sh.
# Usage: geovins/board/setup.sh [--no-build]
# Environment: REGAIN_BOARD_RUNTIME (default /data/regain_runtime), OPENVINS_SOURCE (default its open_vins).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
runtime=${REGAIN_BOARD_RUNTIME:-/data/regain_runtime}
[[ "${1:-}" == --no-build ]] && exit 0
prefix="$runtime/prefix/usr"
export LD_LIBRARY_PATH="$prefix/lib:$prefix/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"
export REGAIN_EXTRA_CXXFLAGS="-I$prefix/include"
export REGAIN_EXTRA_LDLIBS="-L$prefix/lib/aarch64-linux-gnu -l:libboost_system.so.1.65.1"
exec 9>"$repo/.board.lock"
flock -w 900 9
"$repo/native/geovins_filter/build.sh" "${OPENVINS_SOURCE:-$runtime/open_vins}"
