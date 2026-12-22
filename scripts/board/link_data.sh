#!/usr/bin/env bash
# On the board: build $REGAIN_DATA (default ~/regain_data) as symlinks to data that already exists on the board,
# from scripts/data_links/board.tsv ("<path under REGAIN_DATA><TAB><source>", a source starting with ~/ is
# relative to the board home). Existing links are replaced; regular files and directories are never overwritten.
# Usage: scripts/board/link_data.sh [--check]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
table="$here/../data_links/board.tsv"
data="${REGAIN_DATA:-$HOME/regain_data}"
check=0
[[ "${1:-}" == --check ]] && check=1

missing=0
while IFS=$'\t' read -r target source; do
    [[ -z "$target" || "$target" == \#* ]] && continue
    [[ "$source" == "~/"* ]] && source="$HOME/${source#\~/}"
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
done < "$table"

if (( missing )); then
    echo "$missing source(s) missing" >&2
    exit 1
fi
(( check )) && echo "all board sources present" || echo "linked into $data"
