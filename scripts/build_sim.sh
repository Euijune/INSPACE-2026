#!/usr/bin/env bash
# Build the desktop simulation side of REGAIN into build/ (never into another workspace):
#   build/ros2/                         colcon install of sim/ros2_ws/src
#   build/sim/gz_plugins/               Gazebo system plugins (NadirGimbalSystem)
#   build/sim/python/                   pymavlink, fastcrc, pyserial for the mission and GNSS bridges; pyulog for
#                                       scoring PX4 flight logs
#
# Usage: scripts/build_sim.sh [--clean]
#   --clean                remove the previous simulation build outputs first
# PX4 itself is set up separately: third_party/px4/setup_px4.sh. PX4 is reached over MAVLink only (no uXRCE-DDS,
# no px4_msgs).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
clean=0
while [ $# -gt 0 ]; do
    case "$1" in
        --clean) clean=1; shift ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

build="$root/build"
sim_build="$build/sim"
if [ "$clean" = 1 ]; then
    rm -rf "$build/ros2" "$sim_build/colcon" "$sim_build/gz_plugins" "$sim_build/gz_plugins_build" "$sim_build/python"
fi
mkdir -p "$sim_build"

set +u
source "${ROS_SETUP:-/opt/ros/humble/setup.bash}"
set -u
# Everything below runs on the Python interpreter of the ROS 2 installation (the one in the ros2 shebang),
# even when another python3 (e.g. conda) comes first on PATH.
ros_python="$(head -n 1 "$(command -v ros2)" | sed 's/^#! *//; s/ .*//')"
export PATH="$(dirname "$ros_python"):$PATH"

echo "== Python packages for the mission supervisor and GNSS bridge ($ros_python)"
if ! PYTHONPATH="$sim_build/python" "$ros_python" -c "import pymavlink, fastcrc, serial, pyulog" 2>/dev/null; then
    rm -rf "$sim_build/python"
    "$ros_python" -m pip install --quiet --no-deps --no-warn-script-location --target "$sim_build/python" \
        pymavlink==2.4.49 fastcrc==0.3.6 pyserial==3.5 pyulog==1.2.2
fi

echo "== Gazebo plugins"
cmake -S "$root/sim/gz_plugins" -B "$sim_build/gz_plugins_build" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$sim_build/gz_plugins_build" -j "$(nproc)"
mkdir -p "$sim_build/gz_plugins"
cp "$sim_build/gz_plugins_build/libNadirGimbalSystem.so" "$sim_build/gz_plugins/"

echo "== ROS 2 packages"
(
    cd "$sim_build"
    colcon --log-base "$sim_build/colcon/log" build \
        --base-paths "$root/sim/ros2_ws/src" \
        --build-base "$sim_build/colcon/build" \
        --install-base "$build/ros2" \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DPython3_EXECUTABLE="$ros_python" \
        --event-handlers console_direct- summary+
)

echo "Built: $build/ros2, $sim_build/gz_plugins, $sim_build/python"
