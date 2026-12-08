# Dual Elfin03 MuJoCo closed-loop test

`dual_arm_elfin3_torque_grasp.xml` is the supplied MuJoCo plant. Its dynamics,
contacts, 0.001 s timestep, 12 torque motors, wrist force/torque sensors and
grasp object are retained. Only the mesh directory is made package-relative.

The bridge applies `/dual_elfin03/mujoco/torque_command` directly to the 12
MuJoCo motors and publishes measured q/dq on `/joint_states` every 0.004 s.
It also publishes `/mujoco/left_wrench` and `/mujoco/right_wrench`.

Run the complete automatic test in the Melodic container:

```bash
roslaunch dual_elfin03_bringup mujoco_planning_control.launch
```

The launch file starts MuJoCo and its viewer, the dual-world-target planner,
the Pinocchio computed-torque controller, and the original MATLAB
`test_RRT_single_world_target.m` target pair. To keep the system running while
sending goals manually, add `run_single_target_test:=false`.

For a native non-Docker ROS installation, override `mujoco_python` with the
Python executable in which the official `mujoco` package is installed.
