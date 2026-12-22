#!/usr/bin/env bash
# On the board: build the executables of a closed-loop flight into ~/REGAIN/build/aarch64 under the board lock.
#
#   native      bin/native_regain   (native/regain_filter/build.sh with the runtime's OpenVINS and Boost 1.65, ~11 min)
#   joint_init  bin/joint_init      (native/joint_init/build.sh with the runtime's static Ceres)
#   aliked      lib/deform_conv2d_cuda.so, the CUDA kernel of torchvision's deformable convolution used by ALIKED
#               (the Jetson torchvision 0.11.1 wheel has only the CPU kernel); compiled from the torchvision
#               v0.11.1 source and checked against the CPU kernel
#
# Usage: scripts/board/build.sh [native] [joint_init] [aliked] [--force]
#   Without step names every missing output is built; --force rebuilds the named (or all) steps.
# Environment: REGAIN_BOARD_RUNTIME (default ~/h56_geovins_msckf/runtime: prefix/, ceres/, open_vins/, env36/),
#   OPENVINS_SOURCE (default $REGAIN_BOARD_RUNTIME/open_vins), CERES_PREFIX (default $REGAIN_BOARD_RUNTIME/ceres),
#   TORCHVISION_SOURCE (default build/src/vision-v0.11.1, cloned from GitHub when missing),
#   ALIKED_OP (copy this deform_conv2d_cuda.so instead of compiling; it is checked the same way).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$here/env.sh"
root="$REGAIN_ROOT"
build="$root/build/$(uname -m)"
steps=()
force=0
for argument in "$@"; do
    case "$argument" in
        native|joint_init|aliked) steps+=("$argument") ;;
        --force) force=1 ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        *) echo "unknown argument $argument" >&2; exit 2 ;;
    esac
done
(( ${#steps[@]} )) || steps=(native joint_init aliked)
prefix="$REGAIN_BOARD_RUNTIME/prefix/usr"

exec 9>>"$REGAIN_BOARD_LOCK"
flock 9

wanted() {  # wanted STEP OUTPUT
    if (( force )) || [[ ! -e "$2" ]]; then return 0; fi
    echo "$1: $2 exists (use --force to rebuild)"
    return 1
}

build_native() {
    local output="$build/bin/native_regain"
    wanted native "$output" || return 0
    REGAIN_EXTRA_CXXFLAGS="-I$prefix/include" \
    REGAIN_EXTRA_LDLIBS="-L$prefix/lib/aarch64-linux-gnu -l:libboost_system.so.1.65.1" \
        "$root/native/regain_filter/build.sh" "${OPENVINS_SOURCE:-$REGAIN_BOARD_RUNTIME/open_vins}" "$output"
}

build_joint_init() {
    local output="$build/bin/joint_init"
    wanted joint_init "$output" || return 0
    "$root/native/joint_init/build.sh" "${CERES_PREFIX:-$REGAIN_BOARD_RUNTIME/ceres}" "$output"
}

check_aliked_op() {  # check_aliked_op LIBRARY
    "$REGAIN_BOARD_PYTHON" -B - "$1" <<'PY'
import json
import sys
import torch
from torchvision.ops import deform_conv2d

torch.manual_seed(0)
x = torch.randn(1, 2, 12, 12)
weight = torch.randn(3, 2, 3, 3)
offset = torch.rand(1, 18, 10, 10) - 0.5
mask = torch.rand(1, 9, 10, 10)
with torch.no_grad():
    reference = deform_conv2d(x, offset, weight, mask=mask)
    torch.ops.load_library(sys.argv[1])
    device = deform_conv2d(x.cuda(), offset.cuda(), weight.cuda(), mask=mask.cuda()).cpu()
torch.testing.assert_allclose(device, reference, atol=2e-5, rtol=1e-4)
print(json.dumps({'cuda_max_difference': (device - reference).abs().max().item(),
                  'torch': torch.__version__, 'cuda': torch.version.cuda}))
PY
}

build_aliked() {
    local output="$build/lib/deform_conv2d_cuda.so"
    wanted aliked "$output" || return 0
    mkdir -p "$build/lib"
    local stage
    stage=$(mktemp -d "$build/lib/stage.XXXXXX")
    if [[ -n "${ALIKED_OP:-}" ]]; then
        cp "$ALIKED_OP" "$stage/deform_conv2d_cuda.so"
    else
        local vision="${TORCHVISION_SOURCE:-$root/build/src/vision-v0.11.1}"
        if [[ ! -d "$vision/.git" ]]; then
            mkdir -p "$(dirname "$vision")"
            git -c advice.detachedHead=false clone --quiet --depth 1 --branch v0.11.1 https://github.com/pytorch/vision.git "$vision"
        fi
        test "$(git -C "$vision" describe --tags --exact-match)" = v0.11.1
        local torch_config
        mapfile -t torch_config < <("$REGAIN_BOARD_PYTHON" -B - <<'PY'
from pathlib import Path
import torch
import torchvision

assert torch.version.cuda == '10.2' and torch.cuda.get_device_capability() == (7, 2)
assert torchvision.__version__.split('+')[0] == '0.11.1'
print(Path(torch.__file__).resolve().parent)
print(int(torch._C._GLIBCXX_USE_CXX11_ABI))
PY
)
        local torch_dir=${torch_config[0]} abi=${torch_config[1]} cuda=/usr/local/cuda
        "$cuda/bin/nvcc" -ccbin /usr/bin/g++-7 -c "$vision/torchvision/csrc/ops/cuda/deform_conv2d_kernel.cu" \
            -o "$stage/deform_conv2d.o" -std=c++14 -O2 -Xcompiler=-fPIC \
            -gencode=arch=compute_72,code=sm_72 --expt-relaxed-constexpr \
            -D_GLIBCXX_USE_CXX11_ABI="$abi" -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
            -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
            -I"$torch_dir/include" -I"$torch_dir/include/torch/csrc/api/include" \
            -I"$torch_dir/include/TH" -I"$torch_dir/include/THC"
        /usr/bin/g++-7 -shared "$stage/deform_conv2d.o" -o "$stage/deform_conv2d_cuda.so" \
            -L"$torch_dir/lib" -Wl,-rpath,"$torch_dir/lib" -ltorch -ltorch_cpu -ltorch_cuda -lc10_cuda -lc10 \
            -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcudart
        rm "$stage/deform_conv2d.o"
    fi
    check_aliked_op "$stage/deform_conv2d_cuda.so"
    mv "$stage/deform_conv2d_cuda.so" "$output"
    rmdir "$stage"
    echo "built $output"
}

for step in "${steps[@]}"; do
    "build_$step"
done
