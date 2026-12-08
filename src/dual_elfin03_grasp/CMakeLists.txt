cmake_minimum_required(VERSION 3.0.2)
project(dual_elfin03_grasp)
find_package(catkin REQUIRED COMPONENTS
  actionlib dual_elfin03_adaptive_compliance dual_elfin03_closed_chain_transport
  dual_elfin03_hybrid_force_position dual_elfin03_planner dual_elfin03_trajectory_control geometry_msgs
  dual_elfin03_msgs pregrasp_grasp rospy sensor_msgs std_msgs std_srvs trajectory_msgs)
catkin_python_setup()
catkin_package(CATKIN_DEPENDS
  actionlib dual_elfin03_adaptive_compliance dual_elfin03_closed_chain_transport
  dual_elfin03_hybrid_force_position dual_elfin03_planner dual_elfin03_trajectory_control geometry_msgs
  dual_elfin03_msgs pregrasp_grasp rospy sensor_msgs std_msgs std_srvs trajectory_msgs)
catkin_install_python(PROGRAMS
  scripts/dual_elfin03_grasp_controller.py
  scripts/run_stage12_reference.py
  scripts/run_online_sequence.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY config launch DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test)
endif()
