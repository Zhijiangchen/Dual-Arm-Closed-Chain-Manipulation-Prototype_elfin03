#!/usr/bin/env bash
set -euo pipefail

left_robot_ip=${1:-192.168.1.11}
right_robot_ip=${2:-192.168.0.10}
workspace=${WS:-/ws}

export ROS_MASTER_URI=${ROS_MASTER_URI:-http://127.0.0.1:11311}
export ROS_HOSTNAME=${ROS_HOSTNAME:-127.0.0.1}
set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
source "${workspace}/devel/setup.bash"
set -u

echo "[1/7] Python and ROS modules"
if [[ "${ROS_DISTRO}" == "melodic" ]]; then
  /usr/bin/python2 -c "import yaml, enum, genpy, rospy; print('Python2 ROS modules OK')"
  /usr/bin/python2 -c "import dual_elfin03_planner; import dual_elfin03_planner.visualization; print('RRT package OK')"
  /usr/bin/python2 -c "import dual_elfin03_trajectory_control; print('Computed-torque package OK')"
  /usr/bin/python2 -c "import hansrobot_tcp_driver; print('Dual TCP driver package OK')"
else
  /usr/bin/python3 -c "import yaml, genpy, rospy, dual_elfin03_planner, dual_elfin03_trajectory_control; print('Python3 ROS modules OK')"
fi

echo "[2/7] ROS packages"
rospack find dual_elfin03_description
rospack find dual_elfin03_msgs
rospack find dual_elfin03_planner
rospack find dual_elfin03_bringup
rospack find dual_elfin03_trajectory_control
rospack find hansrobot_tcp_driver

echo "[3/7] Executable ROS nodes"
test -x "${workspace}/src/dual_elfin03_planner/scripts/dual_world_target_action_server.py"
test -x "${workspace}/src/dual_elfin03_planner/scripts/rrt_connect_action_server.py"
test -x "${workspace}/src/dual_elfin03_planner/scripts/plan_e03_target.py"
test -s "${workspace}/src/dual_elfin03_trajectory_control/scripts/dual_elfin03_computed_torque_controller.py"
test -x "${workspace}/src/hansrobot_tcp_driver/scripts/dual_hansrobot_tcp_driver.py"

echo "[4/7] Dual Elfin03 URDF"
test -s "${workspace}/src/dual_elfin03_description/urdf/dual_arm_elfin3.urdf"

echo "[5/7] Network tools"
command -v ping
command -v nc
command -v curl

echo "[6/7] Robot networks ${left_robot_ip}, ${right_robot_ip}"
ping -c 1 -W 2 "${left_robot_ip}"
ping -c 1 -W 2 "${right_robot_ip}"
nc -z -w 2 "${left_robot_ip}" 10003
nc -z -w 2 "${right_robot_ip}" 10003
nc -z -w 2 "${left_robot_ip}" 20000
nc -z -w 2 "${right_robot_ip}" 20000

echo "[7/7] X11 (optional)"
if [[ -n "${DISPLAY:-}" ]] && xdpyinfo >/dev/null 2>&1; then
  echo "X11 display OK: ${DISPLAY}"
else
  echo "WARNING: X11 is unavailable; use show_runtime_plot:=false or run xhost +local:docker on the host."
fi

echo "Real-robot runtime check passed"
