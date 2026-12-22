#!/usr/bin/env bash
# Clone PX4-Autopilot at the pinned release into DIR, apply px4.patch, initialise the submodules and build SITL.
#
# Usage: third_party/px4/setup_px4.sh DIR [--no-build]
#   DIR         new or existing PX4 checkout (an existing one must be at the pinned commit)
#   --no-build  stop after applying the patch
# Afterwards point the launcher at it: PX4_ROOT=DIR (the SITL build is DIR/build/px4_sitl_default).
# Environment: PX4_PYTHON_ENV, a Python environment with Tools/setup/requirements.txt installed (default
#   DIR/../px4-python, created with /usr/bin/python3 -m venv when missing); a conda Python on PATH lacks them.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$here/pin.env"
patch="$here/px4.patch"
[ $# -ge 1 ] || { sed -n '2,7p' "$0"; exit 2; }
target="$1"; shift
build=1
for option in "$@"; do
    case "$option" in
        --no-build) build=0 ;;
        *) echo "unknown option: $option" >&2; exit 2 ;;
    esac
done

if [ ! -d "$target/.git" ]; then
    git clone --branch "$PX4_TAG" "$PX4_REPOSITORY" "$target"
fi
head="$(git -C "$target" rev-parse HEAD)"
if [ "$head" != "$PX4_COMMIT" ]; then
    echo "$target is at $head, expected $PX4_COMMIT ($PX4_TAG)" >&2
    exit 1
fi

if git -C "$target" apply --check -R "$patch" 2>/dev/null; then
    echo "px4.patch is already applied"
else
    git -C "$target" apply --index "$patch"
    # PX4's build refuses submodules that are not committed (the patch adds Micro-XRCE-DDS-Client-v3).
    git -C "$target" -c user.name=REGAIN -c user.email=regain@localhost commit -q -m "px4.patch"
fi
git -C "$target" submodule sync --recursive
git -C "$target" submodule update --init --recursive

if [ "$build" = 1 ]; then
    python_env="${PX4_PYTHON_ENV:-$(cd "$target/.." && pwd -P)/px4-python}"
    if [ ! -x "$python_env/bin/python3" ]; then
        /usr/bin/python3 -m venv "$python_env"
        "$python_env/bin/pip" install -q -r "$target/Tools/setup/requirements.txt"
    fi
    export PATH="$python_env/bin:/usr/bin:/bin:/usr/local/bin"
    # Gazebo Harmonic SITL; the launcher starts Gazebo and PX4 itself, so only the build is needed here.
    make -C "$target" px4_sitl
    test -x "$target/build/px4_sitl_default/bin/px4"
    echo "PX4 SITL built: $target/build/px4_sitl_default"
fi
