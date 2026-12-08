cmake_minimum_required(VERSION 3.0.2)
project(dual_elfin03_mujoco)
find_package(catkin REQUIRED COMPONENTS
  actionlib
  dual_elfin03_msgs
  geometry_msgs
  rosgraph_msgs
  rospy
  sensor_msgs
  std_msgs
)
catkin_package(CATKIN_DEPENDS actionlib dual_elfin03_msgs geometry_msgs rosgraph_msgs rospy sensor_msgs std_msgs)
catkin_install_python(
  PROGRAMS scripts/run_single_world_target_test.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(PROGRAMS scripts/dual_elfin03_mujoco_bridge.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY launch DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test/test_mujoco_contract.py)
endif()
