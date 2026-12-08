#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One-shot Stage 1+2 player: Initial -> PreGrasp -> Grasp position."""
from __future__ import absolute_import, division, print_function

import os
import numpy as np
import rospy
import yaml
from scipy.io import loadmat
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from dual_elfin03_grasp import assemble_stage12_reference
from dual_elfin03_planner.ros_conversions import reorder_joint_positions


def _load_reference(path, name):
    path = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isfile(path):
        raise IOError("{} reference not found: {}".format(name, path))
    data = loadmat(path)
    for field in ("time", "q", "dq", "ddq"):
        if field not in data:
            raise ValueError("{} lacks field {}".format(path, field))
    return (np.asarray(data["time"], dtype=float).reshape(-1),
            np.asarray(data["q"], dtype=float),
            np.asarray(data["dq"], dtype=float),
            np.asarray(data["ddq"], dtype=float))


def _trajectory(time_values, q, dq, ddq, names):
    message = JointTrajectory()
    message.header.stamp = rospy.Time.now()
    message.joint_names = list(names)
    for index, time_value in enumerate(time_values):
        point = JointTrajectoryPoint()
        point.positions = q[index].tolist()
        point.velocities = dq[index].tolist()
        point.accelerations = ddq[index].tolist()
        point.time_from_start = rospy.Duration.from_sec(float(time_value))
        message.points.append(point)
    return message


def main():
    rospy.init_node("dual_elfin03_stage12_runner", anonymous=False)
    params = rospy.get_param("/grasp_control")
    with open(rospy.get_param("~planner_config"), "r") as stream:
        planner = yaml.safe_load(stream)
    names = [str(value) for value in planner["jointNames"]]
    stage1 = _load_reference(params["home_to_pregrasp_file"], "stage1")
    stage2 = _load_reference(params["pregrasp_to_grasp_file"], "stage2")
    assembled = assemble_stage12_reference(
        stage1, stage2, params["tare_duration"],
        [params["pregrasp_join_position_tolerance"],
         params["pregrasp_join_velocity_tolerance"],
         params["pregrasp_join_acceleration_tolerance"]])
    feedback = rospy.wait_for_message(
        str(params["ros"]["joint_state_topic"]), JointState, timeout=30.0)
    measured = reorder_joint_positions(feedback.name, feedback.position, names)
    start_error = float(np.max(np.abs(measured-assembled[1][0])))
    if start_error > float(params["initial_position_tolerance"]):
        raise RuntimeError(
            "stage12 reference start differs from measured q by {:.6f} rad"
            .format(start_error))
    publisher = rospy.Publisher(
        rospy.get_param("~trajectory_topic"), JointTrajectory,
        queue_size=1, latch=True)
    complete = rospy.Publisher(
        rospy.get_param("~complete_topic"), Bool, queue_size=1, latch=True)
    complete.publish(Bool(data=False))
    deadline = rospy.Time.now()+rospy.Duration.from_sec(5.0)
    while publisher.get_num_connections() == 0 and rospy.Time.now() < deadline:
        rospy.sleep(0.05)
    if publisher.get_num_connections() == 0:
        raise RuntimeError("no stage12 trajectory consumer connected")
    publisher.publish(_trajectory(*(assembled+(names,))))
    rospy.loginfo(
        "Stage12 published: %d samples, %.3f s; Initial -> PreGrasp -> Grasp",
        assembled[0].size, assembled[0][-1])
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
            "Stage12 final position error {:.6f} rad exceeds {:.6f}"
            .format(final_error, tolerance))
    complete.publish(Bool(data=True))
    rospy.loginfo("Stage12 complete; holding Grasp position")
    rospy.spin()


if __name__ == "__main__":
    main()
