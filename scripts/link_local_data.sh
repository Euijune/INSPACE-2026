#!/usr/bin/env bash
# Build $REGAIN_DATA as symlinks to data that already exists on this machine.
# Each line of scripts/data_links/*.tsv is "<path under REGAIN_DATA><TAB><existing absolute source>".
# Existing links are replaced; regular files and directories are never overwritten.
# Usage: link_local_data.sh [--check]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
data=${REGAIN_DATA:-$HOME/regain_data}
check=0
[[ "${1:-}" == --check ]] && check=1

missing=0
# board.tsv lists data on the Jetson board; scripts/board/link_data.sh reads it there.
while IFS=$'\t' read -r target source; do
    [[ -z "$target" || "$target" == \#* ]] && continue
    if [[ ! -e "$source" ]]; then
        echo "missing source: $source (for $target)" >&2
        missing=$((missing + 1))
        continue
    fi
    (( check )) && continue
    destination="$data/$target"
    mkdir -p "$(dirname "$destination")"
    if [[ -L "$destination" ]]; then
        ln -sfn "$source" "$destination"
    elif [[ -e "$destination" ]]; then
        echo "kept existing non-link: $destination" >&2
    else
        ln -s "$source" "$destination"
    fi
done < <(for table in "$here"/data_links/*.tsv; do [[ "${table##*/}" == board.tsv ]] || cat "$table"; done)

if (( missing )); then
    echo "$missing source(s) missing" >&2
    exit 1
fi
(( check )) && echo "all sources present" || echo "linked into $data"
