#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One-to-one ROS test entry corresponding to test_pregrasp_to_grasp.m."""
from __future__ import absolute_import, division, print_function

import os
import numpy as np
import rospy
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from dual_elfin03_planner.dual_arm_efin3_config import dual_arm_efin3_config
from dual_elfin03_planner.elfin03_fk import rm75_fk
from dual_elfin03_planner.kinematics_utils import rotation_to_rpy
from dual_elfin03_planner.obstacle_create import obstacle_create
from dual_elfin03_planner.ros_conversions import reorder_joint_positions
from dual_elfin03_planner.rrt_StateValid import RRT_StateValid
from dual_elfin03_planner.workspace_analysis import validate_world_frame_contract
from dual_elfin03_planner.visualization import gif_create
from dual_elfin03_planner.visualization.common import configure_matplotlib_backend

from pregrasp_grasp.config import load_pregrasp_grasp_config
from pregrasp_grasp.plan_pregrasp_to_grasp import plan_pregrasp_to_grasp
from pregrasp_grasp.visualization import (
    show_control_reference, show_pregrasp_grasp_result)


def _plain(value, depth=0):
    if depth > 10: return str(value)
    if value is None: return np.zeros((0, 0))
    if isinstance(value, (str, bytes, bool, int, float, np.number, np.ndarray)): return value
    if isinstance(value, dict): return {str(k): _plain(v, depth+1) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return np.asarray([_plain(v, depth+1) for v in value], dtype=object)
    if hasattr(value, "to_dict"): return _plain(value.to_dict(), depth+1)
    return str(value)


def _trajectory(result, names):
    message = JointTrajectory(); message.header.stamp = rospy.Time.now(); message.joint_names = list(names)
    for index, value in enumerate(result.time):
        point = JointTrajectoryPoint()
        point.positions = result.q[index].tolist(); point.velocities = result.dq[index].tolist()
        point.accelerations = result.ddq[index].tolist()
        point.time_from_start = rospy.Duration.from_sec(float(value)); message.points.append(point)
    return message


def _load_pregrasp(stage, cfg):
    if str(stage.test.startSource).lower() == "mat_file":
        from scipy.io import loadmat
        path = os.path.abspath(os.path.expanduser(str(stage.test.inputFile)))
        source = loadmat(path)
        for field in ("time", "q", "dq", "ddq"):
            if field not in source: raise ValueError("Input MAT lacks field {}.".format(field))
        q = np.asarray(source["q"], dtype=float)
        if q.ndim != 2 or q.shape[1] != int(cfg.nq):
            raise ValueError("Input q must be N x {}.".format(cfg.nq))
        return q[-1].copy(), path
    message = rospy.wait_for_message(str(stage.ros.jointStateTopic), JointState, timeout=30.0)
    return reorder_joint_positions(message.name, message.position, cfg.jointNames), "measured_joint_states"


def _save(path, result, q_start, pregrasp_fk, input_file):
    from scipy.io import savemat
    path = os.path.abspath(os.path.expanduser(str(path))); folder = os.path.dirname(path)
    if folder and not os.path.isdir(folder): os.makedirs(folder)
    time_column = np.asarray(result.time).reshape(-1, 1)
    left_goal = result.approachReport.TWorldLeftGoal; right_goal = result.approachReport.TWorldRightGoal
    payload = {
        "time": time_column, "q": result.q, "dq": result.dq, "ddq": result.ddq,
        "qDesiredRef": {"Time": time_column, "Data": result.q, "Name": "qDesiredRef"},
        "dqDesiredRef": {"Time": time_column, "Data": result.dq, "Name": "dqDesiredRef"},
        "ddqDesiredRef": {"Time": time_column, "Data": result.ddq, "Name": "ddqDesiredRef"},
        "qStart": np.asarray(q_start).reshape(1, -1), "qPregrasp": np.asarray(q_start).reshape(1, -1),
        "leftTargetXYZWorld": left_goal[:3, 3].reshape(1, 3),
        "leftTargetRPYWorld": rotation_to_rpy(left_goal[:3, :3]).reshape(1, 3),
        "rightTargetXYZWorld": right_goal[:3, 3].reshape(1, 3),
        "rightTargetRPYWorld": rotation_to_rpy(right_goal[:3, :3]).reshape(1, 3),
        "TWorldLeftPregrasp": pregrasp_fk.TWorldLeftTCP,
        "TWorldRightPregrasp": pregrasp_fk.TWorldRightTCP,
        "TWorldLeftGrasp": left_goal, "TWorldRightGrasp": right_goal,
        "TWorldDualGrasp": np.stack((left_goal, right_goal), axis=2),
        "planResult": _plain(result), "inputFile": str(input_file),
    }
    savemat(path, payload, do_compression=True, long_field_names=True)
    return path


def main():
    rospy.init_node("test_pregrasp_to_grasp", anonymous=False)
    stage = load_pregrasp_grasp_config(rospy.get_param("~stage_config"))
    cfg = dual_arm_efin3_config(
        mounting_mode=str(stage.mountingMode), base_xyz_world=stage.baseXYZWorld,
        base_rpy_world=stage.baseRPYWorld,
        yaml_path=str(rospy.get_param("~planner_config", "")) or None,
        urdf_path=str(rospy.get_param("~urdf_path", "")) or None)
    obstacle = obstacle_create(cfg)
    q_pregrasp, input_file = _load_pregrasp(stage, cfg)
    valid, detail = RRT_StateValid(q_pregrasp, obstacle)
    if not valid: raise RuntimeError("pregrasp is invalid: {}".format(detail.reason))
    validate_world_frame_contract(cfg, obstacle, q_pregrasp)
    pregrasp_fk = rm75_fk(cfg, q_pregrasp)
    print("\n========== previous pregrasp input ==========")
    print("input: {}".format(input_file)); print("qPregrasp: {} deg".format(np.rad2deg(q_pregrasp)))

    result = plan_pregrasp_to_grasp(cfg, obstacle, q_pregrasp, stage.planning)
    print("\n========== PreGrasp -> Grasp planning ==========")
    print("result: {}".format(result.reason)); print("planning/validation time: {:.3f} s".format(result.computationTime))
    if not result.success: raise RuntimeError("pregrasp-to-grasp failed: {}".format(result.reason))
    unexpected = np.max(np.abs(result.qAligned[[i for i in range(12) if i not in (5, 11)]]-q_pregrasp[[i for i in range(12) if i not in (5, 11)]]))
    if unexpected != 0.0: raise AssertionError("alignment changed a joint other than joint_6/12")
    step_error = np.max(np.abs(np.diff(result.time)-float(cfg.controlPeriod)))
    if step_error > 1.0e-9 or result.q.shape != result.dq.shape or result.q.shape != result.ddq.shape:
        raise AssertionError("fixed-grid q/dq/ddq contract failed")
    output = _save(stage.test.outputFile, result, q_pregrasp, pregrasp_fk, input_file)
    print("control reference saved: {}".format(output))

    if bool(stage.test.createFigures):
        configure_matplotlib_backend(show_window=bool(stage.test.showWindow))
        figure = show_pregrasp_grasp_result(cfg, obstacle, result, show=bool(stage.test.showWindow))
        figure.savefig(os.path.expanduser(str(stage.test.figureFile)), dpi=150)
        control_figure = show_control_reference(result.time, result.q, result.dq, result.ddq,
                                                result.alignmentEndPythonIndex,
                                                show=bool(stage.test.showWindow))
        control_figure.savefig(os.path.expanduser(str(stage.test.controlFigureFile)), dpi=150)
    if bool(stage.test.createGif):
        options = {
            "frameRate": cfg.visualization.frameRate,
            "maxAnimationJointStep": cfg.visualization.maxAnimationJointStep,
            "viewAngle": cfg.visualization.viewAngle,
            "livePause": cfg.visualization.livePause,
            "showWindow": bool(stage.test.showWindow),
            "gifFile": os.path.expanduser(str(stage.test.gifFile)),
            "rawLeftTCP": result.desiredLeftTransforms[:3, 3, :].T,
            "rawRightTCP": result.desiredRightTransforms[:3, 3, :].T,
        }
        gif_create(cfg, obstacle, result.q, result.q, options)
    publisher = rospy.Publisher(str(stage.ros.trajectoryTopic), JointTrajectory, queue_size=1, latch=True)
    rospy.sleep(0.5); publisher.publish(_trajectory(result, cfg.jointNames))
    print("trajectory published to {}".format(stage.ros.trajectoryTopic))


if __name__ == "__main__":
    main()
