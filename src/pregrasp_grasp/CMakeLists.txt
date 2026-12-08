cmake_minimum_required(VERSION 3.0.2)
project(pregrasp_grasp)

find_package(catkin REQUIRED COMPONENTS
  actionlib
  dual_elfin03_msgs
  rospy
  sensor_msgs
  trajectory_msgs
)

catkin_python_setup()

catkin_package(CATKIN_DEPENDS
  actionlib
  dual_elfin03_msgs
  rospy
  sensor_msgs
  trajectory_msgs
)

catkin_install_python(PROGRAMS
  scripts/pregrasp_to_grasp_action_server.py
  scripts/test_pregrasp_to_grasp.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test)
endif()
