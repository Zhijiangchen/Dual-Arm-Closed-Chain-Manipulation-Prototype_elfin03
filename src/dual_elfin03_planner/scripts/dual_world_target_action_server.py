#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ROS1 action server for simultaneous left/right Elfin03 TCP planning."""
from __future__ import absolute_import, division, print_function

import actionlib
import numpy as np
import rospy
import traceback
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from dual_elfin03_msgs.msg import (
    PlanDualWorldTargetAction,
    PlanDualWorldTargetFeedback,
    PlanDualWorldTargetResult,
)
from dual_elfin03_planner.dual_world_target_planner import plan_dual_world_targets
from dual_elfin03_planner.dual_arm_efin3_config import dual_arm_efin3_config
from dual_elfin03_planner.obstacle_create import obstacle_create
from dual_elfin03_planner.scene_update import update_scene
from dual_elfin03_planner.ros_conversions import (
    matrix_to_pose_components,
    pose_components_to_matrix,
    reorder_joint_positions,
)


def _pose_matrix(message, world_name):
    if message.header.frame_id and message.header.frame_id != world_name:
        raise ValueError("Target frame must be '{}'.".format(world_name))
    p = message.pose.position
    q = message.pose.orientation
    return pose_components_to_matrix(
        [p.x, p.y, p.z], [q.x, q.y, q.z, q.w]
    )


def _pose_message(matrix, world_name):
    position, quaternion = matrix_to_pose_components(matrix)
    message = PoseStamped()
    message.header.stamp = rospy.Time.now()
    message.header.frame_id = world_name
    message.pose.position.x, message.pose.position.y, message.pose.position.z = position
    message.pose.orientation.x, message.pose.orientation.y = quaternion[0:2]
    message.pose.orientation.z, message.pose.orientation.w = quaternion[2:4]
    return message


def _trajectory_message(trajectory, joint_names):
    message = JointTrajectory()
    message.header.stamp = rospy.Time.now()
    message.joint_names = list(joint_names)
    for index, time_value in enumerate(np.asarray(trajectory.time).reshape(-1)):
        point = JointTrajectoryPoint()
        point.positions = trajectory.position[index, :].tolist()
        point.velocities = trajectory.velocity[index, :].tolist()
        point.accelerations = trajectory.acceleration[index, :].tolist()
        point.time_from_start = rospy.Duration.from_sec(float(time_value))
        message.points.append(point)
    return message


def _trajectory_report_text(report, fallback="not_run"):
    """Map the MATLAB trajectory report onto the ROS result string.

    ``plan_rrt_trajectory_fast`` uses the canonical report field ``message``;
    path-validation reports use ``reason``.  Keep that distinction inside the
    ROS adapter instead of changing either translated report structure.
    """
    if report is None:
        return str(fallback)
    for field_name in ("message", "reason"):
        if isinstance(report, dict):
            value = report.get(field_name, None)
        else:
            value = getattr(report, field_name, None)
        if value is not None and str(value):
            return str(value)
    return str(fallback)


class DualWorldTargetServer(object):
    def __init__(self):
        yaml_path = str(rospy.get_param("~config_yaml", "")) or None
        urdf_path = str(rospy.get_param("~urdf_path", "")) or None
        self.cfg = dual_arm_efin3_config(
            yaml_path=yaml_path, urdf_path=urdf_path)
        self.obstacle = obstacle_create(self.cfg)
        self.latest_joint_state = None
        self.latest_joint_state_received_at = None
        self.joint_state_timeout = float(rospy.get_param(
            "~joint_state_timeout", 0.5))
        if self.joint_state_timeout <= 0.0:
            raise ValueError("joint_state_timeout must be positive")
        self.publisher = rospy.Publisher(
            rospy.get_param("~trajectory_topic", "/dual_elfin03_controller/command"),
            JointTrajectory, queue_size=1,
        )
        self.publish_trajectory_by_default = bool(rospy.get_param(
            "~publish_trajectory_by_default", True))
        rospy.Subscriber(
            rospy.get_param("~joint_states_topic", "/joint_states"),
            JointState, self._joint_state, queue_size=1,
        )
        self.server = actionlib.SimpleActionServer(
            rospy.get_param("~action_name", "plan_dual_world_targets"),
            PlanDualWorldTargetAction, execute_cb=self._execute, auto_start=False,
        )
        self.server.start()

    def _joint_state(self, message):
        self.latest_joint_state = message
        self.latest_joint_state_received_at = rospy.Time.now()

    def _start(self, requested):
        if requested.position:
            source = requested
        else:
            source = self.latest_joint_state
            received_at = self.latest_joint_state_received_at
            if source is None or received_at is None:
                raise ValueError("No start_state and no /joint_states feedback.")
            age = (rospy.Time.now() - received_at).to_sec()
            if age < 0.0 or age > self.joint_state_timeout:
                raise ValueError(
                    "Latest /joint_states is stale ({:.3f} s; limit {:.3f} s)."
                    .format(age, self.joint_state_timeout))
        if source is None:
            raise ValueError("No start_state and no /joint_states feedback.")
        return reorder_joint_positions(source.name, source.position, self.cfg.jointNames)

    def _execute(self, goal):
        feedback = PlanDualWorldTargetFeedback(stage="validating", progress=0.05)
        self.server.publish_feedback(feedback)
        output = PlanDualWorldTargetResult()
        try:
            start = self._start(goal.start_state)
            update_scene(self.cfg, rospy.get_param('/visual_grasp/scene', {}))
            self.obstacle = obstacle_create(self.cfg)
            left = _pose_matrix(goal.left_target_pose, self.cfg.worldName)
            right = _pose_matrix(goal.right_target_pose, self.cfg.worldName)
            options = {
                "maxTotalTime": goal.allowed_computation_time or self.cfg.planning.totalTime,
                "desiredTime": goal.desired_trajectory_time or self.cfg.trajectory.desiredTime,
                "maximumExecutionTime": goal.maximum_execution_time or self.cfg.trajectory.maximumExecutionTime,
                "velocityScale": goal.speed_scale or 1.0,
                "accelerationScale": (goal.speed_scale or 1.0) ** 2,
                "randomSeed": goal.random_seed or self.cfg.rrt.randomSeed,
            }
            feedback.stage = "planning"
            feedback.progress = 0.15
            self.server.publish_feedback(feedback)
            planned = plan_dual_world_targets(
                self.cfg, self.obstacle, start, left, right, options
            )
            output.success = bool(planned.success)
            output.message = str(planned.reason)
            output.computation_time = float(planned.computationTime)
            output.ik_reason = str(planned.ik.reason) if planned.ik is not None else "not_run"
            if not planned.success:
                output.error_code = -4
                exception_identifier = str(getattr(
                    planned, "exceptionIdentifier", ""))
                exception_message = str(getattr(
                    planned, "exceptionMessage", ""))
                exception_traceback = str(getattr(
                    planned, "exceptionTraceback", ""))
                if exception_identifier or exception_message:
                    output.message = "{}:{}:{}".format(
                        planned.reason,
                        exception_identifier or "unknown_exception",
                        exception_message or "no exception message")
                    rospy.logerr(
                        "world-target planning exception: %s\n%s",
                        output.message,
                        exception_traceback or "traceback unavailable")
                else:
                    rospy.logerr("world-target planning failed: %s", output.message)
                output.trajectory_reason = _trajectory_report_text(
                    planned.planningReport, planned.reason)
                self.server.set_aborted(output, output.message)
                return
            output.error_code = 0
            output.trajectory_reason = _trajectory_report_text(
                planned.planningReport, planned.reason)
            output.trajectory = _trajectory_message(planned.trajectory, self.cfg.jointNames)
            output.selected_goal_state.name = list(self.cfg.jointNames)
            output.selected_goal_state.position = planned.qGoal.tolist()
            output.achieved_left_pose = _pose_message(
                planned.goalFK.TWorldLeftTCP, self.cfg.worldName
            )
            output.achieved_right_pose = _pose_message(
                planned.goalFK.TWorldRightTCP, self.cfg.worldName
            )
            if self.publish_trajectory_by_default:
                self.publisher.publish(output.trajectory)
            self.server.set_succeeded(output, output.message)
        except Exception as exception:
            output.success = False
            output.error_code = -6
            output.message = "{}: {}".format(type(exception).__name__, exception)
            rospy.logerr(
                "dual world-target action server exception: %s\n%s",
                output.message, traceback.format_exc())
            self.server.set_aborted(output, output.message)


if __name__ == "__main__":
    rospy.init_node("dual_elfin03_world_target_planner")
    DualWorldTargetServer()
    rospy.spin()
