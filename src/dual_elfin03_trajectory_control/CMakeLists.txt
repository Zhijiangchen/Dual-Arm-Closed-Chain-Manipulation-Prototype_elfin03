cmake_minimum_required(VERSION 3.0.2)
project(dual_elfin03_trajectory_control)
find_package(catkin REQUIRED COMPONENTS
  actionlib
  control_msgs
  dual_elfin03_planner
  rospy
  sensor_msgs
  std_msgs
  trajectory_msgs
)
catkin_python_setup()
catkin_package(CATKIN_DEPENDS
  actionlib control_msgs dual_elfin03_planner rospy sensor_msgs std_msgs trajectory_msgs)
catkin_install_python(
  PROGRAMS scripts/dual_elfin03_computed_torque_controller.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test/test_computed_torque.py)
endif()
install(DIRECTORY config launch DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
