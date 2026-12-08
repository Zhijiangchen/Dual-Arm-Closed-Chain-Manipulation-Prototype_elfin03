#!/usr/bin/env bash
set -euo pipefail
cd "${WS:-/ws}"
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://127.0.0.1:11311}
export ROS_HOSTNAME=${ROS_HOSTNAME:-127.0.0.1}
set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
set -u
/docker/scripts/sync_project.sh
if [[ ! -f src/CMakeLists.txt ]]; then
  catkin_init_workspace src
fi
if command -v rosdep >/dev/null 2>&1; then
  rosdep init 2>/dev/null || true
  rosdep update 2>/dev/null || true
  rosdep install --from-paths src --ignore-src -r -y \
    --skip-keys "dual_elfin03_description pinocchio hpp-fcl python-pil python-rospkg python3-numpy" || true
fi
if [[ "${ROS_DISTRO}" == "melodic" ]]; then
  catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python
else
  catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
fi
set +u
source "${WS:-/ws}/devel/setup.bash"
set -u
if [[ "${ROS_DISTRO}" == "melodic" ]]; then
  /docker/scripts/preflight_melodic.sh
fi
echo "Workspace built for ROS_DISTRO=${ROS_DISTRO}"
