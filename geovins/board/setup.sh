#!/usr/bin/env bash
# Prepare the Jetson Xavier NX for GeoVINS† flights (run on the board, inside ~/REGAIN):
#   1. link the board data listed in geovins/board/data_links.tsv into $REGAIN_DATA (default ~/regain_dataset); tile
#      geometries copied by geovins/deploy.sh to build/data/geovins/tiles are linked as geovins/tiles/<route name>;
#   2. build build/aarch64/bin/native_geovins under the board lock (JetPack 4.6 Boost 1.65 from the runtime prefix).
# Usage: geovins/board/setup.sh [--no-build]
# Environment: REGAIN_BOARD_RUNTIME (default ~/h56_geovins_msckf/runtime), OPENVINS_SOURCE (default its open_vins).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
data=${REGAIN_DATA:-$HOME/regain_dataset}
runtime=${REGAIN_BOARD_RUNTIME:-$HOME/h56_geovins_msckf/runtime}
missing=0
while IFS=$'\t' read -r target source; do
    [[ -z "$target" || "$target" == \#* ]] && continue
    source=${source/#\~/$HOME}
    if [[ ! -e "$source" ]]; then echo "missing board source: $source" >&2; missing=$((missing + 1)); continue; fi
    mkdir -p "$(dirname "$data/$target")"
    if [[ -L "$data/$target" || ! -e "$data/$target" ]]; then ln -sfn "$source" "$data/$target"; fi
done < "$here/data_links.tsv"
if [[ -d "$repo/build/data/geovins/tiles" ]]; then
    mkdir -p "$data/geovins/tiles"
    for tiles in "$repo"/build/data/geovins/tiles/*/; do
        name=$(basename "$tiles")
        [[ -L "$data/geovins/tiles/$name" || ! -e "$data/geovins/tiles/$name" ]] && ln -sfn "${tiles%/}" "$data/geovins/tiles/$name"
    done
fi
(( missing == 0 )) || { echo "$missing board source(s) missing" >&2; exit 1; }
echo "linked into $data"
[[ "${1:-}" == --no-build ]] && exit 0
prefix="$runtime/prefix/usr"
export LD_LIBRARY_PATH="$prefix/lib:$prefix/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"
export REGAIN_EXTRA_CXXFLAGS="-I$prefix/include"
export REGAIN_EXTRA_LDLIBS="-L$prefix/lib/aarch64-linux-gnu -l:libboost_system.so.1.65.1"
exec 9>"$repo/.board.lock"
flock -w 900 9
"$repo/native/geovins_filter/build.sh" "${OPENVINS_SOURCE:-$runtime/open_vins}"
