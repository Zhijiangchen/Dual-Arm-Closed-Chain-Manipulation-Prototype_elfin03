#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plan Stage 1 and Stage 2 online, then execute the selected full sequence."""
from __future__ import absolute_import, division, print_function

import math
import threading

import actionlib
import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from dual_elfin03_grasp import (
    assemble_stage12_reference, joint_trajectory_to_reference)
from dual_elfin03_msgs.msg import (
    PlanDualWorldTargetAction, PlanDualWorldTargetGoal,
    PlanPregraspToGraspAction, PlanPregraspToGraspGoal)
from dual_elfin03_planner.ros_conversions import reorder_joint_positions
from dual_elfin03_grasp.cycle_coordinator import CycleCoordinator, visual_targets


def _vector_param(name, default):
    value = [float(item) for item in rospy.get_param(name, default)]
    if len(value) != 3 or not all(np.isfinite(value)):
        raise ValueError("{} must contain three finite values".format(name))
    return value


def _pose(xyz, rpy_degrees):
    roll, pitch, yaw = [math.radians(value) for value in rpy_degrees]
    cr, sr = math.cos(roll/2.0), math.sin(roll/2.0)
    cp, sp = math.cos(pitch/2.0), math.sin(pitch/2.0)
    cy, sy = math.cos(yaw/2.0), math.sin(yaw/2.0)
    message = PoseStamped()
    message.header.stamp = rospy.Time.now()
    message.header.frame_id = "world"
    message.pose.position.x, message.pose.position.y, message.pose.position.z = xyz
    message.pose.orientation.x = sr*cp*cy-cr*sp*sy
    message.pose.orientation.y = cr*sp*cy+sr*cp*sy
    message.pose.orientation.z = cr*cp*sy-sr*sp*cy
    message.pose.orientation.w = cr*cp*cy+sr*sp*sy
    return message


def _feedback(prefix):
    def callback(message):
        rospy.loginfo("%s: %s %.0f%% %s", prefix, message.stage,
                      100.0*message.progress, message.detail)
    return callback


def _wait_for_subscriber(publisher, timeout, description):
    deadline = rospy.Time.now()+rospy.Duration.from_sec(timeout)
    while publisher.get_num_connections() == 0 and rospy.Time.now() < deadline:
        if rospy.is_shutdown():
            raise rospy.ROSInterruptException("shutdown")
        rospy.sleep(0.05)
    if publisher.get_num_connections() == 0:
        raise RuntimeError("no {} subscriber connected".format(description))


def _wait_for_true(topic, timeout, description):
    received = threading.Event()

    def callback(message):
        if bool(message.data):
            received.set()

    subscriber = rospy.Subscriber(str(topic), Bool, callback, queue_size=1)
    deadline = rospy.Time.now()+rospy.Duration.from_sec(float(timeout))
    try:
        while not received.is_set() and rospy.Time.now() < deadline:
            if rospy.is_shutdown():
                raise rospy.ROSInterruptException("shutdown")
            rospy.sleep(0.05)
    finally:
        subscriber.unregister()
    if not received.is_set():
        raise RuntimeError("{} timed out after {:.3f} s".format(
            description, float(timeout)))


def _trajectory_message(reference, joint_names):
    time_values, q, dq, ddq = reference
    message = JointTrajectory()
    message.header.stamp = rospy.Time.now()
    message.joint_names = list(joint_names)
    for index, time_value in enumerate(time_values):
        point = JointTrajectoryPoint()
        point.positions = q[index].tolist()
        point.velocities = dq[index].tolist()
        point.accelerations = ddq[index].tolist()
        point.time_from_start = rospy.Duration.from_sec(float(time_value))
        message.points.append(point)
    return message


def _plan_stage1(timeout):
    action_name = str(rospy.get_param(
        "~stage1_action", "plan_dual_world_targets"))
    client = actionlib.SimpleActionClient(action_name, PlanDualWorldTargetAction)
    if not client.wait_for_server(rospy.Duration.from_sec(timeout)):
        raise RuntimeError("Stage-1 action server is unavailable")
    goal = PlanDualWorldTargetGoal()
    goal.left_target_pose = _pose(
        _vector_param("~left_target_xyz", [-0.125, 0.0, 0.065]),
        _vector_param("~left_target_rpy_degrees", [0.0, 90.0, 0.0]))
    goal.right_target_pose = _pose(
        _vector_param("~right_target_xyz", [0.125, 0.0, 0.065]),
        _vector_param("~right_target_rpy_degrees", [0.0, -90.0, 0.0]))
    goal.allowed_computation_time = float(rospy.get_param(
        "~allowed_computation_time", 0.0))
    goal.desired_trajectory_time = float(rospy.get_param(
        "~desired_trajectory_time", 0.0))
    goal.maximum_execution_time = float(rospy.get_param(
        "~maximum_execution_time", 0.0))
    goal.speed_scale = float(rospy.get_param("~speed_scale", 1.0))
    goal.random_seed = int(rospy.get_param("~random_seed", 1))
    if not np.isfinite(goal.speed_scale) or goal.speed_scale <= 0.0:
        raise ValueError("speed_scale must be finite and positive")
    rospy.loginfo("online Stage-1 planning started from current /joint_states")
    client.send_goal(goal, feedback_cb=_feedback("Stage-1"))
    if not client.wait_for_result(rospy.Duration.from_sec(timeout)):
        if rospy.is_shutdown():
            raise rospy.ROSInterruptException(
                "shutdown while Stage-1 planning was active")
        client.cancel_goal()
        raise RuntimeError("Stage-1 planning timed out")
    result = client.get_result()
    if result is None or not result.success:
        raise RuntimeError("Stage-1 planning failed: {}".format(
            "no result" if result is None else result.message))
    return result


def _plan_stage2(pregrasp_state, timeout, retreat_distance=0.0):
    action_name = str(rospy.get_param(
        "~stage2_action", "plan_pregrasp_to_grasp"))
    client = actionlib.SimpleActionClient(action_name, PlanPregraspToGraspAction)
    if not client.wait_for_server(rospy.Duration.from_sec(timeout)):
        raise RuntimeError("Stage-2 action server is unavailable")
    goal = PlanPregraspToGraspGoal()
    goal.pregrasp_state = pregrasp_state
    goal.publish_trajectory = False
    goal.retreat_distance = retreat_distance
    # Both manual and visual approaches use the original joint-6 alignment.
    # Only retreat preserves the grasped orientation without tool roll.
    goal.preserve_orientation = retreat_distance > 0
    if retreat_distance > 0:
        rospy.loginfo("Retreat planning from measured transport-end joints: %.3f m along each TCP -Z", retreat_distance)
    else:
        rospy.loginfo("online Stage-2 planning: joint6 alignment, then TCP +Z approach (manual and vision)")
    client.send_goal(goal, feedback_cb=_feedback("Stage-2"))
    if not client.wait_for_result(rospy.Duration.from_sec(timeout)):
        if rospy.is_shutdown():
            raise rospy.ROSInterruptException(
                "shutdown while Stage-2 planning was active")
        client.cancel_goal()
        raise RuntimeError("Stage-2 planning timed out")
    result = client.get_result()
    if result is None or not result.success:
        raise RuntimeError("Stage-2 planning failed: {}".format(
            "no result" if result is None else result.message))
    return result


def main():
    rospy.init_node("dual_elfin03_online_sequence", anonymous=False)
    mode = str(rospy.get_param("~sequence", "stage1234")).lower()
    if mode not in ("stage12", "stage123", "stage1234"):
        raise ValueError("sequence must be stage12, stage123, or stage1234")
    timeout = float(rospy.get_param("~planning_timeout", 600.0))
    if not np.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("planning_timeout must be finite and positive")
    params = rospy.get_param("/grasp_control")
    target_source = rospy.get_param('~target_source', 'manual')
    if target_source not in ('manual', 'vision'): raise ValueError('target_source must be manual or vision')
    finish_cycle = bool(rospy.get_param('~finish_cycle', False))
    project_loop = bool(rospy.get_param('~project_loop', False))
    transport_loop = bool(rospy.get_param('/closed_chain_transport/loop', False))
    if project_loop and (transport_loop or not finish_cycle):
        raise ValueError('project_loop requires finish_cycle=true and transport_loop=false')
    if finish_cycle and (transport_loop or mode != 'stage1234'):
        raise ValueError('finish_cycle requires stage1234 and transport_loop=false')
    stage1_pub = stage2_pub = None
    if mode != "stage12":
        stage1_pub = rospy.Publisher(
            str(params["ros"]["online_stage1_topic"]), JointTrajectory,
            queue_size=1, latch=True)
        stage2_pub = rospy.Publisher(
            str(params["ros"]["online_stage2_topic"]), JointTrajectory,
            queue_size=1, latch=True)
    home = rospy.wait_for_message("/joint_states", JointState, timeout=30.0)
    visual = visual_targets() if target_source == 'vision' else None
    if target_source == 'manual' and rospy.has_param('/visual_grasp/scene'):
        rospy.delete_param('/visual_grasp/scene')
    stage1 = _plan_stage1(timeout)
    if stage1_pub is not None:
        _wait_for_subscriber(stage1_pub, 30.0, "online Stage-1 reference")
        stage1_pub.publish(stage1.trajectory)
    stage2 = _plan_stage2(stage1.selected_goal_state, timeout)
    if stage2_pub is not None:
        _wait_for_subscriber(stage2_pub, 30.0, "online Stage-2 reference")
        stage2_pub.publish(stage2.trajectory)
    names = list(stage1.trajectory.joint_names)
    first = joint_trajectory_to_reference(stage1.trajectory, names)
    second = joint_trajectory_to_reference(stage2.trajectory, names)
    assembled = assemble_stage12_reference(
        first, second, params["tare_duration"],
        [params["pregrasp_join_position_tolerance"],
         params["pregrasp_join_velocity_tolerance"],
         params["pregrasp_join_acceleration_tolerance"]])
    if mode == "stage12":
        feedback = rospy.wait_for_message(
            str(params["ros"]["joint_state_topic"]), JointState, timeout=5.0)
        measured = reorder_joint_positions(feedback.name, feedback.position, names)
        start_error = float(np.max(np.abs(measured-first[1][0])))
        if start_error > float(params["initial_position_tolerance"]):
            raise RuntimeError(
                "online Stage-12 start differs from measured q by {:.6f} rad"
                .format(start_error))
        command = rospy.Publisher(
            rospy.get_param("~trajectory_topic",
                            "/dual_elfin03_controller/command"),
            JointTrajectory, queue_size=1, latch=True)
        complete = rospy.Publisher(
            rospy.get_param("~complete_topic",
                            "/dual_elfin03_online/complete"),
            Bool, queue_size=1, latch=True)
        complete.publish(Bool(data=False))
        _wait_for_subscriber(command, 5.0, "trajectory controller")
        command.publish(_trajectory_message(assembled, names))
        rospy.loginfo("online Stage-12 executing: %d points, %.3f s",
                      assembled[0].size, assembled[0][-1])
        if bool(rospy.get_param("~wait_for_execution_complete", False)):
            _wait_for_true(
                rospy.get_param(
                    "~execution_complete_topic",
                    "/dual_elfin03_driver/trajectory_complete"),
                float(rospy.get_param("~execution_complete_timeout", 300.0)),
                "physical Stage-12 execution")
        else:
            rospy.sleep(float(assembled[0][-1])+float(rospy.get_param(
                "~completion_margin", 2.5)))
        final_feedback = rospy.wait_for_message(
            str(params["ros"]["joint_state_topic"]), JointState, timeout=2.0)
        final_q = reorder_joint_positions(
            final_feedback.name, final_feedback.position, names)
        final_error = float(np.max(np.abs(final_q-assembled[1][-1])))
        tolerance = float(rospy.get_param("~final_position_tolerance", 0.02))
        if final_error > tolerance:
            raise RuntimeError(
                "online Stage-12 final error {:.6f} exceeds {:.6f} rad"
                .format(final_error, tolerance))
        complete.publish(Bool(data=True))
        rospy.loginfo("online Stage-12 complete; holding Grasp position")
    else:
        rospy.loginfo(
            "online %s references delivered; grasp controller owns execution",
            mode)
        if finish_cycle:
            CycleCoordinator(home, params).run(stage2, visual, _plan_stage1, _plan_stage2,
                                               _trajectory_message, timeout)
    rospy.spin()


if __name__ == "__main__":
    main()
