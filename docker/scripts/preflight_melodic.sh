#!/usr/bin/env bash
set -euo pipefail

workspace=${WS:-/ws}
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://127.0.0.1:11311}
export ROS_HOSTNAME=${ROS_HOSTNAME:-127.0.0.1}
set +u
source /opt/ros/melodic/setup.bash
source "${workspace}/devel/setup.bash"
set -u

echo "[preflight] Python 2 ROS imports"
/usr/bin/python2 -c "import yaml, enum, genpy, rospy; print('yaml/enum/genpy/rospy OK')"

echo "[preflight] Python 2 syntax"
/usr/bin/python2 -m compileall -q \
  "${workspace}/src/dual_elfin03_planner/src" \
  "${workspace}/src/dual_elfin03_planner/scripts" \
  "${workspace}/src/dual_elfin03_planner/test" \
  "${workspace}/src/dual_elfin03_trajectory_control/src" \
  "${workspace}/src/dual_elfin03_trajectory_control/scripts" \
  "${workspace}/src/pregrasp_grasp/src" \
  "${workspace}/src/pregrasp_grasp/scripts" \
  "${workspace}/src/pregrasp_grasp/test" \
  "${workspace}/src/dual_elfin03_adaptive_compliance/src" \
  "${workspace}/src/dual_elfin03_adaptive_compliance/scripts" \
  "${workspace}/src/dual_elfin03_adaptive_compliance/test" \
  "${workspace}/src/dual_elfin03_grasp/src" \
  "${workspace}/src/dual_elfin03_grasp/scripts" \
  "${workspace}/src/dual_elfin03_grasp/test" \
  "${workspace}/src/hansrobot_tcp_driver/src" \
  "${workspace}/src/hansrobot_tcp_driver/scripts" \
  "${workspace}/src/hansrobot_tcp_driver/test"
/usr/bin/python2 -m py_compile \
  "${workspace}/src/dual_elfin03_planner/scripts/dual_world_target_action_server.py" \
  "${workspace}/src/dual_elfin03_planner/scripts/rrt_connect_action_server.py" \
  "${workspace}/src/dual_elfin03_planner/scripts/plan_e03_target.py" \
  "${workspace}/src/dual_elfin03_trajectory_control/scripts/dual_elfin03_computed_torque_controller.py" \
  "${workspace}/src/pregrasp_grasp/scripts/pregrasp_to_grasp_action_server.py" \
  "${workspace}/src/pregrasp_grasp/scripts/test_pregrasp_to_grasp.py" \
  "${workspace}/src/dual_elfin03_adaptive_compliance/scripts/wrench_source_adapter.py" \
  "${workspace}/src/dual_elfin03_adaptive_compliance/scripts/hps_ft060e_processor.py" \
  "${workspace}/src/dual_elfin03_adaptive_compliance/scripts/dual_ft_mode_realtime_plot.py" \
  "${workspace}/src/dual_elfin03_adaptive_compliance/scripts/test_hps_ft060e_ros.py" \
  "${workspace}/src/dual_elfin03_grasp/scripts/dual_elfin03_grasp_controller.py" \
  "${workspace}/src/dual_elfin03_grasp/scripts/run_stage12_reference.py" \
  "${workspace}/src/dual_elfin03_grasp/scripts/run_online_sequence.py" \
  "${workspace}/src/hansrobot_tcp_driver/scripts/dual_hansrobot_tcp_driver.py"

echo "[preflight] ROS package imports"
/usr/bin/python2 -c "import dual_elfin03_planner; import dual_elfin03_planner.visualization; from dual_elfin03_planner import check_goal_workspace, prepare_collision_fast_mode; assert callable(check_goal_workspace); assert callable(prepare_collision_fast_mode); print('dual_elfin03_planner exports OK')"
/usr/bin/python2 -c "from dual_elfin03_planner.loadefin3robot import loadefin3robot; from dual_elfin03_planner.dual_arm_efin3_config import dual_arm_efin3_config; assert callable(loadefin3robot) and callable(dual_arm_efin3_config); print('canonical dual-arm config and loadefin3robot loader OK')"
/usr/bin/python2 -c "from dual_elfin03_planner.plan_rrt_trajectory_fast import plan_rrt_trajectory_fast; from dual_elfin03_planner.plan_world_target_rrt import plan_world_target_rrt; from dual_elfin03_planner.prepare_collision_fast_mode import prepare_collision_fast_mode; from dual_elfin03_planner.prepare_rrt_parallel_pool import prepare_rrt_parallel_pool; assert all(callable(item) for item in (plan_rrt_trajectory_fast, plan_world_target_rrt, prepare_collision_fast_mode, prepare_rrt_parallel_pool)); print('four canonical MATLAB planner modules OK')"
/usr/bin/python2 -m nose -q "${workspace}/src/dual_elfin03_planner/test/test_relative_kinematics_shared_pass.py"
/usr/bin/python2 -c "import imp; from dual_elfin03_planner.config_node import ConfigNode; module=imp.load_source('dual_world_target_action_server_preflight', '${workspace}/src/dual_elfin03_planner/scripts/dual_world_target_action_server.py'); report=ConfigNode.from_mapping({'success': True, 'message': 'trajectory_success'}); assert module._trajectory_report_text(report) == 'trajectory_success'; print('dual-world Action result adapter OK')"
/usr/bin/python2 -c "from dual_elfin03_trajectory_control.computed_torque import ComputedTorqueParameters, compute_computed_torque; assert callable(compute_computed_torque); print('computed-torque package exports OK')"
/usr/bin/python2 -c "from dual_elfin03_msgs.msg import PlanPregraspToGraspAction; from pregrasp_grasp.plan_pregrasp_to_grasp import plan_pregrasp_to_grasp; from pregrasp_grasp.align_dual_joint6_world_x import align_dual_joint6_world_x; assert callable(plan_pregrasp_to_grasp) and callable(align_dual_joint6_world_x); print('pregrasp-to-grasp Action/core imports OK')"
/usr/bin/python2 -m nose -q "${workspace}/src/pregrasp_grasp/test/test_math_utils.py"
/usr/bin/python2 -m nose -q "${workspace}/src/pregrasp_grasp/test/test_matlab_reference_parity.py"
/usr/bin/python2 -m nose -q "${workspace}/src/pregrasp_grasp/test/test_validation_environment.py"
/usr/bin/python2 -m nose -q "${workspace}/src/dual_elfin03_adaptive_compliance/test/test_adaptive_compliance.py"
/usr/bin/python2 -m nose -q "${workspace}/src/dual_elfin03_adaptive_compliance/test/test_hps_ft060e_processor.py"
/usr/bin/python2 -m nose -q "${workspace}/src/dual_elfin03_grasp/test/test_grasp_core.py"
/usr/bin/python2 -m nose -q "${workspace}/src/dual_elfin03_grasp/test/test_stage12_reference.py"
/usr/bin/python2 -c "from dual_elfin03_adaptive_compliance import FTPreprocessor, GraspAdmittance; from dual_elfin03_grasp import GraspSupervisor; assert callable(FTPreprocessor) and callable(GraspAdmittance) and callable(GraspSupervisor); print('adaptive grasp core imports OK')"
/usr/bin/python2 -m nose -q "${workspace}/src/hansrobot_tcp_driver/test/test_dual_tcp_core.py"
/usr/bin/python2 -c "from hansrobot_tcp_driver import DualArmCommandBuffer, split_dual_arm; assert callable(split_dual_arm); print('dual TCP driver core imports OK')"

echo "[preflight] URDF/xacro paths"
if grep -R -nE 'filename="/home/|filename="/root/' \
    "${workspace}/src/dual_elfin03_description/urdf"; then
  echo "ERROR: absolute host path remains in an Elfin xacro file" >&2
  exit 1
fi
test -s "${workspace}/src/dual_elfin03_description/urdf/dual_arm_elfin3.urdf"

echo "[preflight] Pinocchio collision planning context"
/usr/bin/python2 -c "from dual_elfin03_planner.config_node import ConfigNode; from dual_elfin03_planner.dual_arm_efin3_config import dual_arm_efin3_config; from dual_elfin03_planner.plan_world_target_rrt import apply_world_target_defaults; cfg=dual_arm_efin3_config(yaml_path='${workspace}/src/dual_elfin03_planner/config/dual_arm_efin3_config.yaml', urdf_path='${workspace}/src/dual_elfin03_description/urdf/dual_arm_elfin3.urdf', load_robot_model=False, validate=True); options=apply_world_target_defaults({}, cfg); assert cfg.robot is None and cfg.nq == 12 and len(cfg.jointNames) == 12; assert isinstance(options.ik, ConfigNode) and options.ik.maxSolveTime == cfg.planning.ikTime; print('Dual Elfin03 YAML/derived-field/planner-options contract OK')"
/usr/bin/python2 -c "import numpy as np; from dual_elfin03_planner.dual_arm_efin3_config import dual_arm_efin3_config; from dual_elfin03_planner.obstacle_create import obstacle_create; from dual_elfin03_planner.collision_backend_check import collision_backend_check; cfg=dual_arm_efin3_config(yaml_path='${workspace}/src/dual_elfin03_planner/config/dual_arm_efin3_config.yaml', urdf_path='${workspace}/src/dual_elfin03_description/urdf/dual_arm_elfin3.urdf', load_robot_model=True, validate=True); obs=obstacle_create(cfg); check=collision_backend_check(cfg.qPlanningStart, obs); assert check.success, '%s: %s' % (check.exceptionIdentifier, check.exceptionMessage); assert cfg.nq == 12; assert cfg.robot.model.existFrame(cfg.leftEEName); assert cfg.robot.model.existFrame(cfg.rightEEName); assert len(obs.geometryModel.geometryObjects)>0; assert all(hasattr(item, 'geometry') and hasattr(item, 'placement') for item in obs.env); np.testing.assert_allclose(cfg.qMax, [6.28]*12); print('Dual Elfin03 collision execution/context/joint contract OK')"

echo "[preflight] ROS entrypoints"
test -x "${workspace}/src/dual_elfin03_planner/scripts/dual_world_target_action_server.py"
test -x "${workspace}/src/dual_elfin03_planner/scripts/rrt_connect_action_server.py"
test -x "${workspace}/src/dual_elfin03_planner/scripts/plan_e03_target.py"
test -s "${workspace}/src/dual_elfin03_trajectory_control/scripts/dual_elfin03_computed_torque_controller.py"
test -x "${workspace}/src/pregrasp_grasp/scripts/pregrasp_to_grasp_action_server.py"
test -x "${workspace}/src/pregrasp_grasp/scripts/test_pregrasp_to_grasp.py"
test -x "${workspace}/src/dual_elfin03_adaptive_compliance/scripts/wrench_source_adapter.py"
test -x "${workspace}/src/dual_elfin03_adaptive_compliance/scripts/hps_ft060e_processor.py"
test -x "${workspace}/src/dual_elfin03_adaptive_compliance/scripts/dual_ft_mode_realtime_plot.py"
test -x "${workspace}/src/dual_elfin03_adaptive_compliance/scripts/test_hps_ft060e_ros.py"
test -x "${workspace}/src/dual_elfin03_grasp/scripts/dual_elfin03_grasp_controller.py"
test -x "${workspace}/src/dual_elfin03_grasp/scripts/run_stage12_reference.py"
test -x "${workspace}/src/dual_elfin03_grasp/scripts/run_online_sequence.py"
test -x "${workspace}/src/hansrobot_tcp_driver/scripts/dual_hansrobot_tcp_driver.py"
rospack find dual_elfin03_planner >/dev/null
rospack find dual_elfin03_trajectory_control >/dev/null
rospack find dual_elfin03_description >/dev/null
rospack find dual_elfin03_msgs >/dev/null
rospack find pregrasp_grasp >/dev/null
rospack find dual_elfin03_adaptive_compliance >/dev/null
rospack find dual_elfin03_grasp >/dev/null
rospack find hansrobot_tcp_driver >/dev/null
rospack find rrt_visual_grasp >/dev/null
/usr/bin/python2 -m py_compile "${workspace}/src/rrt_visual_grasp/scripts/visual_grasp_node.py"
/usr/bin/python2 -m compileall -q "${workspace}/src/rrt_visual_grasp/src"
/usr/bin/python2 -c "from dual_elfin03_msgs.srv import CycleCommand; from dual_elfin03_msgs.msg import PlanPregraspToGraspGoal; g=PlanPregraspToGraspGoal(); assert hasattr(g, 'retreat_distance'); assert hasattr(g, 'preserve_orientation'); from rrt_visual_grasp.pose_window import PoseWindow; print('visual ROS interfaces OK')"
echo "[preflight] Full-cycle imports and placed-object transform"
/usr/bin/python2 - <<'PY'
import numpy as np
import dual_elfin03_grasp.transport_scene as scene
print('transport_scene loaded from: ' + scene.__file__)
from dual_elfin03_grasp.transport_scene import placed_object_pose
from dual_elfin03_grasp.cycle_coordinator import CycleCoordinator, visual_targets
from dual_elfin03_grasp.cycle_execution import CycleExecution
tcp = np.eye(4)
tcp[2, 3] = 0.01
np.testing.assert_allclose(placed_object_pose(tcp, np.eye(4), 0.02, 0.0), np.eye(4))
assert callable(CycleCoordinator) and callable(visual_targets) and callable(CycleExecution)
print('Full-cycle imports and placed-object transform OK')
PY
command -v ping >/dev/null
command -v nc >/dev/null

echo "Melodic preflight passed"
