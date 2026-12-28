# Source this file (bash) before running anything under sim/:
#   source sim/launch/env.sh
# It sources ROS 2 Humble and the REGAIN ROS workspace built by scripts/build_sim.sh,
# puts the ROS 2 Python interpreter first on PATH, and puts the vendored mission Python packages
# (pymavlink) and the repository on PYTHONPATH.
# ROS_SETUP overrides the ROS 2 setup script.
_regain_sim_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export REGAIN_ROOT="${REGAIN_ROOT:-$_regain_sim_root}"
_regain_nounset=0; case $- in *u*) _regain_nounset=1; set +u;; esac
source "${ROS_SETUP:-/opt/ros/humble/setup.bash}"
if [ ! -f "$REGAIN_ROOT/build/ros2/setup.bash" ]; then
    echo "REGAIN ROS workspace is not built; run scripts/build_sim.sh" >&2
    [ "$_regain_nounset" = 1 ] && set -u
    return 1
fi
source "$REGAIN_ROOT/build/ros2/setup.bash"
[ "$_regain_nounset" = 1 ] && set -u
# python3 must be the interpreter of the ROS 2 installation (the ros2 shebang), also when conda is active.
REGAIN_SIM_PYTHON="$(head -n 1 "$(command -v ros2)" | sed 's/^#! *//; s/ .*//')"
export REGAIN_SIM_PYTHON
export PATH="$(dirname "$REGAIN_SIM_PYTHON"):$PATH"
export PYTHONPATH="$REGAIN_ROOT/build/sim/python:$REGAIN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
# Camera images (2.76 MB) through shared memory instead of UDP fragments (see the profile).
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$REGAIN_ROOT/sim/launch/fastdds_shm.xml}"
unset _regain_sim_root _regain_nounset
