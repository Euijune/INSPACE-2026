#!/usr/bin/env bash
# Build the KOA FC firmware the way the vendor did (desktop only; nothing is flashed).
#   source    PX4-Autopilot at 0202d394 (boards/koadrone/koafc), tagged v1.16.2-1.0.1 like the vendor build
#   compiler  GNU Arm Embedded Toolchain 9-2020-q2-update (GCC 9.3.1 20200408), the one in the vendor image
# Outputs in $OUT (default build/koa_fw under the repository): koafc_stock.px4 and, with --pwm-out-sim,
# koafc_pwm_out_sim.px4 (CONFIG_MODULES_SIMULATION_PWM_OUT_SIM=y, needed for HiTL).
# Usage: firmware/koafc/build_koafc.sh [--pwm-out-sim]
# Environment: OUT, PX4_PYTHON_ENV (Python with PX4's Tools/setup/requirements.txt; default build/px4-python).
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
out="${OUT:-$repo/build/koa_fw}"
commit=0202d394a0c5db252c1c73d39aef0208c333bde8
tag=v1.16.2-1.0.1
gcc=gcc-arm-none-eabi-9-2020-q2-update
python_env="${PX4_PYTHON_ENV:-$repo/build/px4-python}"
variants=(stock)
[[ "${1:-}" == --pwm-out-sim ]] && variants+=(pwm_out_sim)
mkdir -p "$out/toolchain"
if [ ! -x "$out/toolchain/$gcc/bin/arm-none-eabi-gcc" ]; then
    curl -sSL -o "$out/toolchain/gcc9.tar.bz2" \
        "https://developer.arm.com/-/media/Files/downloads/gnu-rm/9-2020q2/$gcc-x86_64-linux.tar.bz2"
    tar -xjf "$out/toolchain/gcc9.tar.bz2" -C "$out/toolchain" && rm "$out/toolchain/gcc9.tar.bz2"
fi
src="$out/PX4-Autopilot"
if [ ! -d "$src/.git" ]; then
    git init -q "$src"
    git -C "$src" remote add origin https://github.com/PX4/PX4-Autopilot.git
    git -C "$src" fetch -q --depth 1 origin "$commit"
    git -C "$src" checkout -q FETCH_HEAD
fi
git -C "$src" tag -f "$tag" "$commit" >/dev/null
[ ! -x "$python_env/bin/python3" ] && { /usr/bin/python3 -m venv "$python_env"
    "$python_env/bin/pip" install -q -r "$src/Tools/setup/requirements.txt"; }
export PATH="$out/toolchain/$gcc/bin:$python_env/bin:/usr/bin:/bin:/usr/local/bin"
board="$src/boards/koadrone/koafc/default.px4board"
for variant in "${variants[@]}"; do
    rm -rf "$src/build/koadrone_koafc_default"
    [ "$variant" = pwm_out_sim ] && echo "CONFIG_MODULES_SIMULATION_PWM_OUT_SIM=y" >> "$board"
    if ! make -C "$src" koadrone_koafc_default > "$out/build_$variant.log" 2>&1; then
        git -C "$src" checkout -q -- "$board"; tail -20 "$out/build_$variant.log"; exit 1
    fi
    git -C "$src" checkout -q -- "$board"
    cp "$src/build/koadrone_koafc_default/koadrone_koafc_default.px4" "$out/koafc_$variant.px4"
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(sys.argv[1], d['image_size'], 'of', d['image_maxsize'], 'bytes,', d['git_identity'])" "$out/koafc_$variant.px4"
done
