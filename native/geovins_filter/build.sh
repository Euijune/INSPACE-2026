#!/usr/bin/env bash
# Build the GeoVINS† native filter (same source for the x86 desktop/server and the Jetson Xavier NX).
# Usage: build.sh OPENVINS_SOURCE [OUTPUT]
# OpenVINS objects are compiled into REGAIN/build/<arch>/openvins on first use (shared with the REGAIN filter);
# the binary goes to build/<arch>/bin/native_geovins.
# Platform extras: REGAIN_EXTRA_CXXFLAGS (e.g. -I<prefix>/include for Boost 1.65 on JetPack 4.6) and REGAIN_EXTRA_LDLIBS
# (e.g. -L<prefix>/lib/aarch64-linux-gnu -l:libboost_system.so.1.65.1).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
openvins=$(realpath "${1:?usage: build.sh OPENVINS_SOURCE [OUTPUT]}")
machine=$(uname -m)
build="$repo/build/$machine"
output=$(realpath -m "${2:-$build/bin/native_geovins}")
objects="$build/openvins"
mkdir -p "$build"
"$here/../openvins_objects.sh" "$openvins" "$objects"

architecture=(-march=native)
[[ "$machine" == aarch64 ]] && architecture=(-mcpu=cortex-a57)
read -ra opencv_include <<< "$(pkg-config --cflags opencv4)"
read -ra opencv_lib <<< "$(pkg-config --libs opencv4)"
read -ra extra_cxx <<< "${REGAIN_EXTRA_CXXFLAGS:-}"
read -ra extra_ld <<< "${REGAIN_EXTRA_LDLIBS:-}"
stage=$(mktemp -d "$build/stage.XXXXXXXX")
trap 'rm -r "$stage"' EXIT
"${CXX:-g++}" -std=c++14 -O3 "${architecture[@]}" -DROS_AVAILABLE=0 -DENABLE_ARUCO_TAGS=0 \
    -I"${EIGEN_INCLUDE:-/usr/include/eigen3}" -I"$openvins/ov_core/src" -I"$openvins/ov_msckf/src" -I"$here/src" \
    "${opencv_include[@]}" "${extra_cxx[@]}" "$here/src/native_geovins.cpp" "$objects"/*.o \
    "${opencv_lib[@]}" "${extra_ld[@]}" -o "$stage/native_geovins"
install -D -m 755 "$stage/native_geovins" "$output"
echo "built $output"
