#!/usr/bin/env bash
# Build the desktop simulation side of REGAIN into build/ (never into another workspace):
#   build/ros2/                         colcon install of sim/ros2_ws/src (and px4_msgs unless reused)
#   build/sim/gz_plugins/               Gazebo system plugins (NadirGimbalSystem)
#   build/sim/python/                   pymavlink, fastcrc, pyserial for the mission and GNSS bridges; pyulog for
#                                       scoring PX4 flight logs
#   build/sim/micro_xrce_agent/         Micro-XRCE-DDS-Agent (only with --with-agent)
#
# Usage: scripts/build_sim.sh [--px4-msgs-prefix DIR] [--with-agent] [--clean]
#   --px4-msgs-prefix DIR  reuse an existing px4_msgs install (v1.17.0) as an underlay instead of building it
#                          (same as PX4_MSGS_PREFIX=DIR)
#   --with-agent           build Micro-XRCE-DDS-Agent (see third_party/VERSIONS.md); otherwise pass an existing
#                          binary to the launcher with XRCE_AGENT or --xrce-agent
#   --clean                remove the previous simulation build outputs first
# PX4 itself is set up separately: third_party/px4/setup_px4.sh.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
px4_msgs_prefix="${PX4_MSGS_PREFIX:-}"
with_agent=0
clean=0
while [ $# -gt 0 ]; do
    case "$1" in
        --px4-msgs-prefix) px4_msgs_prefix="$2"; shift 2 ;;
        --with-agent) with_agent=1; shift ;;
        --clean) clean=1; shift ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

versions() { awk -F'|' -v key="$1" '$2 ~ "^ *"key" *$" {gsub(/ /, "", $4); print $4}' "$root/third_party/VERSIONS.md"; }
px4_msgs_ref="$(versions px4_msgs)"
agent_ref="$(versions Micro-XRCE-DDS-Agent)"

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
base_paths=("$root/sim/ros2_ws/src")
if [ -n "$px4_msgs_prefix" ]; then
    set +u; source "$px4_msgs_prefix/setup.bash"; set -u
else
    px4_msgs_src="$sim_build/src/px4_msgs"
    if [ ! -d "$px4_msgs_src" ]; then
        git clone --quiet --depth 1 --branch "$px4_msgs_ref" https://github.com/PX4/px4_msgs.git "$px4_msgs_src"
    fi
    base_paths+=("$px4_msgs_src")
fi
(
    cd "$sim_build"
    colcon --log-base "$sim_build/colcon/log" build \
        --base-paths "${base_paths[@]}" \
        --build-base "$sim_build/colcon/build" \
        --install-base "$build/ros2" \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DPython3_EXECUTABLE="$ros_python" \
        --event-handlers console_direct- summary+
)

if [ "$with_agent" = 1 ]; then
    echo "== Micro-XRCE-DDS-Agent $agent_ref"
    agent_src="$sim_build/src/Micro-XRCE-DDS-Agent"
    if [ ! -d "$agent_src" ]; then
        git clone --quiet --depth 1 --branch "$agent_ref" https://github.com/eProsima/Micro-XRCE-DDS-Agent.git "$agent_src"
    fi
    cmake -S "$agent_src" -B "$sim_build/micro_xrce_agent_build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$sim_build/micro_xrce_agent" >/dev/null
    # The agent's superbuild (UAGENT_SUPERBUILD) installs Fast-CDR, Fast-DDS and the client into
    # CMAKE_INSTALL_PREFIX but not the agent; a second, non-superbuild pass installs the agent with a run path to
    # the prefix's lib/. Fast-DDS needs foonathan_memory; ROS 2 Humble ships it (ROS_SETUP, default /opt/ros/humble).
    ros_prefix="$(dirname "${ROS_SETUP:-/opt/ros/humble/setup.bash}")"
    export CMAKE_PREFIX_PATH="$ros_prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
    cmake --build "$sim_build/micro_xrce_agent_build" -j "$(nproc)"
    cmake -S "$agent_src" -B "$sim_build/micro_xrce_agent_build" -DUAGENT_SUPERBUILD=OFF \
        -DCMAKE_INSTALL_RPATH='$ORIGIN/../lib' >/dev/null
    cmake --build "$sim_build/micro_xrce_agent_build" -j "$(nproc)"
    cmake --install "$sim_build/micro_xrce_agent_build" >/dev/null
    test -x "$sim_build/micro_xrce_agent/bin/MicroXRCEAgent"
fi

echo "Built: $build/ros2, $sim_build/gz_plugins, $sim_build/python"
