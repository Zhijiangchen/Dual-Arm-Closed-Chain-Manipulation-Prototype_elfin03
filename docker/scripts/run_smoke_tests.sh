#!/usr/bin/env bash
set -euo pipefail

cd /ws
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://127.0.0.1:11311}
export ROS_HOSTNAME=${ROS_HOSTNAME:-127.0.0.1}
set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
set -u
if [ -f /ws/devel/setup.bash ]; then
  set +u
  source /ws/devel/setup.bash
  set -u
fi
export PYTHONPATH="/ws/src/dual_elfin03_planner/src:/ws/src/dual_elfin03_trajectory_control/src:${PYTHONPATH:-}"

python - <<'PY'
from __future__ import print_function
import sys
print('Python executable:', sys.executable)
print('Python version:', sys.version)

from dual_elfin03_planner.ros_conversions import rpy_to_quaternion_xyzw
from dual_elfin03_planner.prepare_rrt_parallel_pool import prepare_rrt_parallel_pool
from dual_elfin03_planner.workspace_checks import segment_intersects_box

q = rpy_to_quaternion_xyzw([0.0, 0.0, 0.0])
assert len(q) == 4
assert segment_intersects_box([-2, 0, 0], [2, 0, 0], [1, 1, 1])
report = prepare_rrt_parallel_pool(1)
assert hasattr(report, 'to_dict') or isinstance(report, dict) or hasattr(report, 'available')
print('Core import/smoke tests OK')
PY

# Pure conversion and 12-DOF configuration checks.
python -m unittest discover -s /ws/src/dual_elfin03_planner/test -p 'test_dual_*.py'
python -m unittest discover -s /ws/src/dual_elfin03_planner/test -p 'test_rrt_primitives.py'
python -m unittest discover -s /ws/src/dual_elfin03_planner/test -p 'test_step09_independent_algorithms.py'
python -m unittest discover -s /ws/src/dual_elfin03_trajectory_control/test -p 'test_*.py'

echo "Smoke tests finished for ROS_DISTRO=${ROS_DISTRO}"
