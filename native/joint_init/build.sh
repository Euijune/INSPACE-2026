#!/usr/bin/env bash
# Build the joint-initialisation solver (same source for the x86 desktop/server and the Jetson Xavier NX).
# Usage: build.sh CERES_PREFIX [OUTPUT]
# CERES_PREFIX holds include/ and lib/libceres.a of a static Ceres 2.0 built with MINIGLOG and without
# gflags, LAPACK or SuiteSparse. The binary goes to REGAIN/build/<arch>/bin/joint_init by default.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
ceres=$(realpath "${1:?usage: build.sh CERES_PREFIX [OUTPUT]}")
machine=$(uname -m)
output=$(realpath -m "${2:-$repo/build/$machine/bin/joint_init}")
eigen=${EIGEN_INCLUDE:-/usr/include/eigen3}
architecture=(-march=native)
[[ "$machine" == aarch64 ]] && architecture=(-mcpu=cortex-a57)
mkdir -p "$(dirname "$output")"
stage=$(mktemp -d "$(dirname "$output")/stage.XXXXXXXX")
trap 'rm -r "$stage"' EXIT
"${CXX:-g++}" -std=c++14 -O3 "${architecture[@]}" -DNDEBUG -I"$eigen" -I"$ceres/include" \
    -I"$ceres/include/ceres/internal/miniglog" "$here/src/joint_init.cpp" -o "$stage/joint_init" \
    -L"$ceres/lib" -lceres -lpthread
install -D -m 755 "$stage/joint_init" "$output"
echo "built $output"
