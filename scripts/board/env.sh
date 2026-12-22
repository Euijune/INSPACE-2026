# Source on the Jetson Xavier NX before running REGAIN code there:
#   source ~/REGAIN/scripts/board/env.sh
# Sets the REGAIN locations, the board Python and the library path of the runtime prefix (GDAL, Boost 1.65
# for the native filter), and the OpenBLAS/CUDA settings of JetPack 4.6.
# REGAIN_DATA (default /data/regain_dataset) is the board part of the REGAIN dataset (scripts/board/sync_data.sh).
# REGAIN_BOARD_RUNTIME (default /data/regain_runtime) holds env36/ (Python 3.6 with CUDA torch 1.10),
# sp_lg_py36/, prefix/, ceres/ and open_vins/; it is only read.
_regain_board_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export REGAIN_ROOT="${REGAIN_ROOT:-$_regain_board_root}"
export REGAIN_DATA="${REGAIN_DATA:-/data/regain_dataset}"
export REGAIN_RUNS="${REGAIN_RUNS:-$REGAIN_ROOT/runs}"
export REGAIN_BOARD_RUNTIME="${REGAIN_BOARD_RUNTIME:-/data/regain_runtime}"
export REGAIN_BOARD_PYTHON="${REGAIN_BOARD_PYTHON:-$REGAIN_BOARD_RUNTIME/env36/bin/python}"
export REGAIN_BOARD_TORCH_PYTHON="${REGAIN_BOARD_TORCH_PYTHON:-$REGAIN_BOARD_RUNTIME/sp_lg_py36/bin/python}"
_regain_prefix="$REGAIN_BOARD_RUNTIME/prefix/usr"
export LD_LIBRARY_PATH="$_regain_prefix/lib:$_regain_prefix/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_CORETYPE=ARMV8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$REGAIN_ROOT/build/cuda_cache}"
export REGAIN_BOARD_LOCK="${REGAIN_BOARD_LOCK:-$REGAIN_ROOT/.board.lock}"
export PYTHONPATH="$REGAIN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
unset _regain_board_root _regain_prefix
