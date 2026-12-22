#!/usr/bin/env bash
# Build the REGAIN native filter (same source for the x86 server and the Jetson Xavier NX).
# Usage: build.sh OPENVINS_SOURCE [OUTPUT]
# OpenVINS objects are compiled into REGAIN/build/<arch>/openvins on first use; the binary goes to build/<arch>/bin.
# Platform extras: REGAIN_EXTRA_CXXFLAGS (e.g. -I<prefix>/include) and REGAIN_EXTRA_LDLIBS
# (e.g. -l:libboost_system.so.1.65.1 on JetPack 4.6).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
openvins=$(realpath "${1:?usage: build.sh OPENVINS_SOURCE [OUTPUT]}")
machine=$(uname -m)
build="$repo/build/$machine"
output=$(realpath -m "${2:-$build/bin/native_regain}")
objects="$build/openvins"
mkdir -p "$build"
"$here/../openvins_objects.sh" "$openvins" "$objects"

stage=$(mktemp -d "$build/stage.XXXXXXXX")
trap 'rm -r "$stage"' EXIT
src="$here/src"
# The filter is GeoVINS v2's native loop with three source transformations applied in order.
python3 -B "$src/prepare_virtual_update.py" "$src/native_online_v2.cpp" "$stage/proposed.cpp"
python3 -B "$src/prepare_replay_commands.py" "$stage/proposed.cpp" "$stage/recovery.cpp"
python3 -B "$src/prepare_dispatcher.py" "$stage/recovery.cpp" "$stage/direct.cpp"

read -ra opencv_include <<< "$(pkg-config --cflags opencv4)"
read -ra opencv_lib <<< "$(pkg-config --libs opencv4)"
find_symbol() {
    local symbol
    symbol=$(nm "$objects/$1" | awk -v pattern="$2" '$2=="T" && $3 ~ pattern {print $3}')
    if [[ -z "$symbol" || "$symbol" == *$'\n'* ]]; then
        echo "Expected one symbol matching $2 in $1" >&2
        return 2
    fi
    printf '%s\n' "$symbol"
}
ekf_update=$(find_symbol StateHelper.o StateHelper9EKFUpdateE)
ekf_propagation=$(find_symbol StateHelper.o StateHelper14EKFPropagationE)
propagate_and_clone=$(find_symbol Propagator.o Propagator19propagate_and_cloneE)

architecture=(-march=native)
[[ "$machine" == aarch64 ]] && architecture=(-mcpu=cortex-a57)
common=(-std=c++14 -O1 "${architecture[@]}" -DROS_AVAILABLE=0 -DENABLE_ARUCO_TAGS=0
    -I"${EIGEN_INCLUDE:-/usr/include/eigen3}" -I"$openvins/ov_core/src" -I"$openvins/ov_msckf/src"
    -I"$src" "${opencv_include[@]}")
read -ra extra_cxx <<< "${REGAIN_EXTRA_CXXFLAGS:-}"
read -ra extra_ld <<< "${REGAIN_EXTRA_LDLIBS:-}"
common+=("${extra_cxx[@]}")
cxx="${CXX:-g++}"
"$cxx" "${common[@]}" -c "$stage/direct.cpp" -o "$stage/direct.o"
"$cxx" "${common[@]}" -c "$src/inflation.cpp" -o "$stage/inflation.o"
"$cxx" "${common[@]}" -c "$src/ladder.cpp" -o "$stage/ladder.o"
"$cxx" "${common[@]}" "-DREGAIN_EKF_UPDATE=$ekf_update" -c "$src/protocol.cpp" -o "$stage/protocol.o"
"$cxx" "${common[@]}" "-DREGAIN_EKF_PROPAGATION=$ekf_propagation" \
    "-DREGAIN_PROPAGATE_AND_CLONE=$propagate_and_clone" -c "$src/position_process_noise.cpp" -o "$stage/position_process_noise.o"
"$cxx" "-Wl,--wrap=$ekf_update" "-Wl,--wrap=$ekf_propagation" "-Wl,--wrap=$propagate_and_clone" \
    "$stage"/{direct,inflation,ladder,protocol,position_process_noise}.o "$objects"/*.o "${opencv_lib[@]}" "${extra_ld[@]}" \
    -o "$stage/native_regain"
install -D -m 755 "$stage/native_regain" "$output"
echo "built $output"
