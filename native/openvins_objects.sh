#!/usr/bin/env bash
# Compile the OpenVINS units that the REGAIN filter links against.
# Usage: build_openvins_objects.sh OPENVINS_SOURCE OUTPUT_DIR
# OPENVINS_SOURCE is an OpenVINS checkout (tested with commit 69488123).
set -euo pipefail
openvins=$(realpath "${1:?usage: build_openvins_objects.sh OPENVINS_SOURCE OUTPUT_DIR}")
output=$(realpath -m "${2:?usage: build_openvins_objects.sh OPENVINS_SOURCE OUTPUT_DIR}")
mkdir -p "$output"

architecture=(-march=native)
[[ "$(uname -m)" == aarch64 ]] && architecture=(-mcpu=cortex-a57)
read -ra opencv_include <<< "$(pkg-config --cflags opencv4)"
flags=(-std=c++14 -O3 "${architecture[@]}" -DROS_AVAILABLE=0 -DENABLE_ARUCO_TAGS=0
    -I"${EIGEN_INCLUDE:-/usr/include/eigen3}" -I"$openvins/ov_core/src" -I"$openvins/ov_msckf/src"
    "${opencv_include[@]}")
read -ra extra_cxx <<< "${REGAIN_EXTRA_CXXFLAGS:-}"
flags+=("${extra_cxx[@]}")

units=(
    ov_msckf/src/state/State ov_msckf/src/state/StateHelper ov_msckf/src/state/Propagator
    ov_msckf/src/update/UpdaterHelper ov_msckf/src/update/UpdaterMSCKF ov_msckf/src/update/UpdaterSLAM
    ov_core/src/types/Landmark ov_core/src/utils/print
    ov_core/src/feat/FeatureInitializer ov_core/src/feat/Feature ov_core/src/feat/FeatureDatabase
)
for unit in "${units[@]}"; do
    object="$output/$(basename "$unit").o"
    [[ -f "$object" ]] || "${CXX:-g++}" "${flags[@]}" -c "$openvins/$unit.cpp" -o "$object"
done
echo "OpenVINS objects in $output"
