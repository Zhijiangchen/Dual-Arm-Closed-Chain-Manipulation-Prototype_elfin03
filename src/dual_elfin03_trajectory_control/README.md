# Dual Elfin03 trajectory control

This package is the maintainable ROS Melodic conversion of
`Copy_of_elfin3_joint_control_torque` model version 1.67. It intentionally does
not compile the generated Simscape plant or MATLAB rigid-body support library.
Those files describe the MuJoCo/Simscape test plant, not the deployable control
law, and require proprietary generated dependencies.

The preserved controller is:

```
a_c = ddq_d + Ksp (q_d - q[k-1]) + Ksd (dq_d - dq[k-1])
tau = saturate(M(q[k-1]) a_c + C(q[k-1],dq[k-1]) + g(q[k-1]))
Ksp = diag(wn^2)
Ksd = diag(2 zeta wn)
```

Pinocchio `crba` replaces the MATLAB Mass Matrix block. Pinocchio
`nonLinearEffects` replaces the sum of the generated Velocity Product Torque
and Gravity Torque blocks. Reference interpolation, the 250 Hz zero-order
control update, one-cycle state delay, gains and torque saturation are retained.

The node accepts the existing planner output directly on
`/dual_elfin03_controller/command` (`trajectory_msgs/JointTrajectory`) and also
implements `control_msgs/FollowJointTrajectoryAction`. Both inputs use the same
single-execution control path. It consumes `sensor_msgs/JointState` and
publishes the 12 torques as `std_msgs/Float64MultiArray`.

Torque publication is disabled by default. Set
`command_output_enabled:=true` only after remapping the command topic to a
verified effort/torque driver and checking joint order.
