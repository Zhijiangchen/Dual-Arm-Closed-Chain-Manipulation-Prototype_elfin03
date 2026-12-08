cmake_minimum_required(VERSION 3.0.2)
project(dual_elfin03_adaptive_compliance)
find_package(catkin REQUIRED COMPONENTS geometry_msgs rospy std_msgs std_srvs)
catkin_python_setup()
catkin_package(CATKIN_DEPENDS geometry_msgs rospy std_msgs std_srvs)
catkin_install_python(PROGRAMS
  scripts/wrench_source_adapter.py
  scripts/hps_ft060e_processor.py
  scripts/hps_ft060e_serial_driver.py
  scripts/hps_ft060e_test_coordinator.py
  scripts/dual_ft_mode_realtime_plot.py
  scripts/test_hps_ft060e_ros.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY config launch DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test)
endif()
