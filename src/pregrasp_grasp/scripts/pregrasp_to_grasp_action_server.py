#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ROS action adapter: measured pregrasp -> MATLAB-equivalent grasp trajectory."""
from __future__ import absolute_import, division, print_function

import traceback
import copy
import actionlib
import numpy as np
import rospy
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from dual_elfin03_msgs.msg import (
    PlanPregraspToGraspAction, PlanPregraspToGraspFeedback,
    PlanPregraspToGraspResult)
from dual_elfin03_planner.dual_arm_efin3_config import dual_arm_efin3_config
from dual_elfin03_planner.obstacle_create import obstacle_create
from dual_elfin03_planner.scene_update import update_scene
from dual_elfin03_planner.ros_conversions import reorder_joint_positions
from pregrasp_grasp.config import load_pregrasp_grasp_config
from pregrasp_grasp.plan_pregrasp_to_grasp import plan_pregrasp_to_grasp


def _trajectory_message(result, joint_names):
    message = JointTrajectory()
    message.header.stamp = rospy.Time.now()
    message.joint_names = list(joint_names)
    for index, time_value in enumerate(np.asarray(result.time).reshape(-1)):
        point = JointTrajectoryPoint()
        point.positions = result.q[index].tolist()
        point.velocities = result.dq[index].tolist()
        point.accelerations = result.ddq[index].tolist()
        point.time_from_start = rospy.Duration.from_sec(float(time_value))
        message.points.append(point)
    return message


def _joint_state(names, values):
    message = JointState()
    message.header.stamp = rospy.Time.now()
    message.name = list(names)
    message.position = np.asarray(values, dtype=float).reshape(-1).tolist()
    return message


class PregraspToGraspActionServer(object):
    def __init__(self):
        stage_config_file = rospy.get_param("~stage_config")
        self.stage = load_pregrasp_grasp_config(stage_config_file)
        planner_yaml = str(rospy.get_param("~planner_config", "")).strip() or None
        urdf_path = str(rospy.get_param("~urdf_path", "")).strip() or None
        self.cfg = dual_arm_efin3_config(
            mounting_mode=str(self.stage.mountingMode),
            base_xyz_world=self.stage.baseXYZWorld,
            base_rpy_world=self.stage.baseRPYWorld,
            yaml_path=planner_yaml, urdf_path=urdf_path)
        self.obstacle = obstacle_create(self.cfg)
        self.latest_state = None
        self.latest_received = None
        self.timeout = float(self.stage.ros.jointStateTimeout)
        self.publisher = rospy.Publisher(
            str(self.stage.ros.trajectoryTopic), JointTrajectory, queue_size=1)
        self.publish_trajectory_by_default = bool(rospy.get_param(
            "~publish_trajectory_by_default",
            bool(self.stage.ros.publishTrajectoryByDefault)))
        rospy.Subscriber(str(self.stage.ros.jointStateTopic), JointState,
                         self._state_callback, queue_size=1)
        self.server = actionlib.SimpleActionServer(
            str(self.stage.ros.actionName), PlanPregraspToGraspAction,
            execute_cb=self._execute, auto_start=False)
        self.server.start()
        rospy.loginfo("pregrasp-to-grasp server ready: %s", self.stage.ros.actionName)

    def _state_callback(self, message):
        self.latest_state = message
        self.latest_received = rospy.Time.now()

    def _start(self, requested):
        if requested.position:
            source = requested
        else:
            source = self.latest_state
            if source is None or self.latest_received is None:
                raise ValueError("No pregrasp_state and no measured joint feedback.")
            age = (rospy.Time.now()-self.latest_received).to_sec()
            if age < 0.0 or age > self.timeout:
                raise ValueError("Measured joint feedback is stale ({:.3f} s).".format(age))
        return reorder_joint_positions(source.name, source.position, self.cfg.jointNames)

    def _execute(self, goal):
        output = PlanPregraspToGraspResult()
        try:
            self.server.publish_feedback(PlanPregraspToGraspFeedback(
                stage="validating_pregrasp", progress=0.05))
            q_pregrasp = self._start(goal.pregrasp_state)
            update_scene(self.cfg, rospy.get_param('/visual_grasp/scene', {}))
            self.obstacle = obstacle_create(self.cfg)
            options = copy.deepcopy(self.stage.planning)
            if not np.isfinite(goal.retreat_distance) or goal.retreat_distance < 0:
                raise ValueError('retreat_distance must be finite and nonnegative')
            if goal.retreat_distance > 0:
                options.approachDistance = -float(goal.retreat_distance)
                options.approachDuration = max(5.0, options.approachDuration)
            options.preserveOrientation = bool(goal.preserve_orientation or goal.retreat_distance > 0)
            self.server.publish_feedback(PlanPregraspToGraspFeedback(
                stage="joint6_alignment_and_cartesian_approach", progress=0.20))
            def planning_progress(stage, progress):
                self.server.publish_feedback(PlanPregraspToGraspFeedback(
                    stage=stage, progress=progress))
            planned = plan_pregrasp_to_grasp(
                self.cfg, self.obstacle, q_pregrasp, options,
                progress_callback=planning_progress)
            output.success = bool(planned.success)
            output.message = str(planned.reason)
            output.computation_time = float(planned.computationTime)
            output.alignment_reason = str(
                planned.alignmentReport.reason if planned.alignmentReport is not None else "not_run")
            output.approach_reason = str(
                planned.approachReport.reason if planned.approachReport is not None else "not_run")
            output.path_validation_reason = str(
                planned.pathValidation.reason if planned.pathValidation is not None else "not_run")
            if not planned.success:
                output.error_code = -4
                self.server.set_aborted(output, output.message)
                return
            left_final = np.asarray(
                planned.approachReport.TWorldLeftFinal, dtype=float)
            right_final = np.asarray(
                planned.approachReport.TWorldRightFinal, dtype=float)
            world_axis = np.asarray(
                self.stage.planning.worldXAxis, dtype=float).reshape(3)
            world_axis /= np.linalg.norm(world_axis)
            rospy.loginfo(
                "Stage-2 model endpoint: left_tcp_xyz=%s right_tcp_xyz=%s "
                "tcp_separation=%.6f m",
                np.array2string(left_final[:3, 3], precision=6),
                np.array2string(right_final[:3, 3], precision=6),
                float(np.linalg.norm(
                    right_final[:3, 3] - left_final[:3, 3])),
            )
            rospy.loginfo(
                "Stage-2 model axes: left_x=%s left_z=%s right_x=%s "
                "right_z=%s; x_dot_world_axis=[%.9f, %.9f]",
                np.array2string(left_final[:3, 0], precision=6),
                np.array2string(left_final[:3, 2], precision=6),
                np.array2string(right_final[:3, 0], precision=6),
                np.array2string(right_final[:3, 2], precision=6),
                float(np.dot(left_final[:3, 0], world_axis)),
                float(np.dot(right_final[:3, 0], world_axis)),
            )
            output.error_code = 0
            output.trajectory = _trajectory_message(planned, self.cfg.jointNames)
            output.aligned_state = _joint_state(self.cfg.jointNames, planned.qAligned)
            output.grasp_state = _joint_state(self.cfg.jointNames, planned.qGrasp)
            output.maximum_velocity_ratio = float(planned.constraintReport.maximumVelocityRatio)
            output.maximum_acceleration_ratio = float(planned.constraintReport.maximumAccelerationRatio)
            self.server.publish_feedback(PlanPregraspToGraspFeedback(
                stage="publishing_control_reference", progress=0.95))
            if bool(goal.publish_trajectory) or self.publish_trajectory_by_default:
                self.publisher.publish(output.trajectory)
            self.server.set_succeeded(output, output.message)
        except Exception as exception:
            output.success = False; output.error_code = -6
            output.message = "{}: {}".format(type(exception).__name__, exception)
            rospy.logerr("pregrasp-to-grasp exception: %s\n%s",
                         output.message, traceback.format_exc())
            self.server.set_aborted(output, output.message)


def main():
    rospy.init_node("pregrasp_to_grasp_planner", anonymous=False)
    PregraspToGraspActionServer()
    rospy.spin()


if __name__ == "__main__":
    main()
