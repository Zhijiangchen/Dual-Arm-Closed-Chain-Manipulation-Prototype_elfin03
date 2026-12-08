#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Send the original MATLAB single-world-target case into the ROS pipeline."""
from __future__ import absolute_import, division, print_function

import math

import actionlib
import rospy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from dual_elfin03_msgs.msg import (
    PlanDualWorldTargetAction, PlanDualWorldTargetGoal)


def _vector_param(name, default, size):
    value = [float(item) for item in rospy.get_param(name, default)]
    if len(value) != size or not all(
            not math.isnan(item) and not math.isinf(item) for item in value):
        raise ValueError("{} must contain {} finite values".format(name, size))
    return value


def _pose(xyz, rpy_degrees):
    roll, pitch, yaw = [math.radians(value) for value in rpy_degrees]
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    message = PoseStamped()
    message.header.frame_id = "world"
    message.header.stamp = rospy.Time.now()
    message.pose.position.x, message.pose.position.y, message.pose.position.z = xyz
    message.pose.orientation.x = sr * cp * cy - cr * sp * sy
    message.pose.orientation.y = cr * sp * cy + sr * cp * sy
    message.pose.orientation.z = cr * cp * sy - sr * sp * cy
    message.pose.orientation.w = cr * cp * cy + sr * sp * sy
    return message


def _feedback(message):
    rospy.loginfo("planner stage=%s progress=%.0f%% %s",
                  message.stage, 100.0 * message.progress, message.detail)


def main():
    rospy.init_node("dual_elfin03_mujoco_single_target_test", anonymous=False)
    action_name = str(rospy.get_param("~action_name", "plan_dual_world_targets"))
    rospy.loginfo("waiting for dual-arm joint feedback")
    rospy.wait_for_message("/joint_states", JointState, timeout=30.0)
    torque_topic = str(rospy.get_param(
        "~torque_command_topic", "/dual_elfin03/mujoco/torque_command"))
    if bool(rospy.get_param("~wait_for_torque_ready", True)):
        rospy.loginfo("waiting for computed-torque controller readiness")
        rospy.wait_for_message(torque_topic, Float64MultiArray, timeout=30.0)
    client = actionlib.SimpleActionClient(action_name, PlanDualWorldTargetAction)
    if not client.wait_for_server(rospy.Duration(30.0)):
        raise RuntimeError("planning action server is unavailable")

    goal = PlanDualWorldTargetGoal()
    # Defaults are the exact MATLAB test_RRT_single_world_target.m targets.
    goal.left_target_pose = _pose(
        _vector_param("~left_target_xyz", [-0.125, 0.0, 0.065], 3),
        _vector_param("~left_target_rpy_degrees", [0.0, 90.0, 0.0], 3))
    goal.right_target_pose = _pose(
        _vector_param("~right_target_xyz", [0.125, 0.0, 0.065], 3),
        _vector_param("~right_target_rpy_degrees", [0.0, -90.0, 0.0], 3))
    goal.allowed_computation_time = float(rospy.get_param(
        "~allowed_computation_time", 0.0))
    goal.desired_trajectory_time = float(rospy.get_param(
        "~desired_trajectory_time", 0.0))
    goal.maximum_execution_time = float(rospy.get_param(
        "~maximum_execution_time", 0.0))
    goal.speed_scale = float(rospy.get_param("~speed_scale", 1.0))
    goal.random_seed = int(rospy.get_param("~random_seed", 1))
    if (goal.speed_scale <= 0.0 or math.isnan(goal.speed_scale)
            or math.isinf(goal.speed_scale)):
        raise ValueError("speed_scale must be finite and positive")
    rospy.loginfo("sending dual-arm world target; speed_scale=%.3f",
                  goal.speed_scale)
    client.send_goal(goal, feedback_cb=_feedback)
    client.wait_for_result()
    result = client.get_result()
    if result is None or not result.success:
        raise RuntimeError("planning failed: {}".format(
            "no result" if result is None else result.message))
    rospy.loginfo("planning succeeded; %d points published to controller: %s",
                  len(result.trajectory.points), result.message)


if __name__ == "__main__":
    main()
