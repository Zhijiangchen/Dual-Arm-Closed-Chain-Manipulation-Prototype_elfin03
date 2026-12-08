cmake_minimum_required(VERSION 3.0.2)
project(dual_elfin03_planner)

find_package(catkin REQUIRED COMPONENTS
  actionlib
  geometry_msgs
  rospy
  dual_elfin03_msgs
  sensor_msgs
  trajectory_msgs
  visualization_msgs
)

# Install src/dual_elfin03_planner as a real Python package.
catkin_python_setup()

catkin_package(
  CATKIN_DEPENDS
    actionlib
    geometry_msgs
    rospy
    dual_elfin03_msgs
    sensor_msgs
    trajectory_msgs
    visualization_msgs
)

catkin_install_python(
  PROGRAMS
    scripts/rrt_connect_action_server.py
    scripts/dual_world_target_action_server.py
    scripts/plan_e03_target.py
    scripts/test_e03_config.py
    scripts/test_e03_fk.py
    scripts/test_e03_ik.py
    scripts/test_obstacle_create.py
    scripts/test_rrt_state_valid.py
    scripts/test_rrt_path_functions.py
    scripts/test_world_frame_contract.py
    scripts/test_harvest_workspace_prior.py
    scripts/integration_tests/test_goal_workspace_feasibility.py
    scripts/integration_tests/test_scene.py
    scripts/integration_tests/test_relative_pose.py
    scripts/integration_tests/test_single_world_target_trajectory.py
    scripts/integration_tests/test_continuous_world_targets.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(
  DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test)
endif()
