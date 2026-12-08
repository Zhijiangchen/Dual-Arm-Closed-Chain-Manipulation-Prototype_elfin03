#!/usr/bin/env python
from __future__ import print_function

import argparse
import math
import os
import sys
import actionlib
import rospkg
import rospy
import yaml
from geometry_msgs.msg import PoseStamped
from dual_elfin03_msgs.msg import PlanWorldTargetAction, PlanWorldTargetGoal


def _quaternion_from_rpy_degrees(roll_deg, pitch_deg, yaw_deg):
    roll = math.radians(float(roll_deg))
    pitch = math.radians(float(pitch_deg))
    yaw = math.radians(float(yaw_deg))
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def pose(x, y, z, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0,
         frame_id="world"):
    msg = PoseStamped()
    msg.header.frame_id = str(frame_id)
    msg.pose.position.x = x
    msg.pose.position.y = y
    msg.pose.position.z = z
    quaternion = _quaternion_from_rpy_degrees(
        roll_deg, pitch_deg, yaw_deg)
    msg.pose.orientation.x = quaternion[0]
    msg.pose.orientation.y = quaternion[1]
    msg.pose.orientation.z = quaternion[2]
    msg.pose.orientation.w = quaternion[3]
    return msg


def feedback_callback(feedback):
    print("stage={} progress={:.0f}% detail={}".format(
        feedback.stage, 100.0 * float(feedback.progress), feedback.detail))


def _default_config_path():
    package_path = rospkg.RosPack().get_path("dual_elfin03_planner")
    return os.path.join(
        package_path, "config", "dual_arm_efin3_config.yaml"
    )


def _six_finite(values, field_name):
    values = [float(value) for value in values]
    if len(values) != 6 or not all(
        not math.isnan(value) and not math.isinf(value) for value in values
    ):
        raise ValueError("{} must contain six finite values".format(field_name))
    return values


def _target_from_yaml(entry, field_name):
    if isinstance(entry, (list, tuple)):
        return _six_finite(entry, field_name)
    if not isinstance(entry, dict):
        raise ValueError("{} must be a mapping or six-value list".format(
            field_name))
    position = entry.get("position", entry.get("xyz"))
    rpy_degrees = entry.get("rpyDegrees", entry.get("rpyDeg", [0, 0, 0]))
    if position is None or len(position) != 3 or len(rpy_degrees) != 3:
        raise ValueError(
            "{} requires position/xyz and three RPY degree values".format(
                field_name))
    return _six_finite(list(position) + list(rpy_degrees), field_name)


def _load_request_config(config_path):
    with open(config_path, "r") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("request config root must be a mapping")

    frames = data.get("frames", {})
    base_xyz = list(frames.get("baseXYZWorld", [0.0, 0.0, 0.0]))
    base_rpy_rad = list(frames.get("baseRPYWorld", [0.0, 0.0, 0.0]))
    if len(base_xyz) != 3 or len(base_rpy_rad) != 3:
        raise ValueError("frames base pose must contain XYZ and RPY triples")
    base_values = _six_finite(
        base_xyz + [math.degrees(float(value)) for value in base_rpy_rad],
        "frames base pose",
    )

    request = data.get("planningRequest", {})
    planning = data.get("planning", {})
    trajectory = data.get("trajectory", {})
    rrt = data.get("rrt", {})
    raw_targets = request.get("targetPosesWorld")
    if raw_targets is None and request.get("targetPoseWorld") is not None:
        raw_targets = [request.get("targetPoseWorld")]
    if raw_targets is None:
        raw_targets = []
    if not isinstance(raw_targets, list):
        raise ValueError("planningRequest.targetPosesWorld must be a list")
    targets = [
        _target_from_yaml(entry, "targetPosesWorld[{}]".format(index))
        for index, entry in enumerate(raw_targets)
    ]
    return {
        "frame": str(frames.get("worldName", "world")),
        "base_pose": base_values,
        "targets": targets,
        "mounting_mode": str(data.get("mountingMode", "pedestal")),
        "planning_time": float(planning.get("totalTime", 0.0)),
        "trajectory_time": float(trajectory.get("desiredTime", 0.0)),
        "random_seed": int(rrt.get("randomSeed", 1)),
    }


def _parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Plan one or more ordered world-frame E03 TCP poses. RPY angles "
            "are specified in degrees."
        ),
        epilog=(
            "Legacy XYZ: 0.50 0.00 0.35; full pose: "
            "0.50 0.00 0.35 0 90 0; continuous: "
            "--pose 0.50 0.00 0.35 0 90 0 "
            "--pose 0.48 0.10 0.32 0 90 0"
        ),
    )
    parser.add_argument(
        "values", nargs="*", type=float,
        help="single target: X Y Z [ROLL_DEG PITCH_DEG YAW_DEG]",
    )
    parser.add_argument(
        "--pose", dest="poses", action="append", nargs=6, type=float,
        metavar=("X", "Y", "Z", "ROLL_DEG", "PITCH_DEG", "YAW_DEG"),
        help="ordered target pose; repeat this option for a continuous list",
    )
    parser.add_argument(
        "--base-pose", nargs=6, type=float,
        default=None,
        metavar=("X", "Y", "Z", "ROLL_DEG", "PITCH_DEG", "YAW_DEG"),
        help=(
            "robot-base pose in the world frame; position is metres and "
            "RPY is degrees (default: frames base pose from config YAML)"
        ),
    )
    parser.add_argument("--frame", default=None)
    parser.add_argument("--mounting-mode", default=None,
                        choices=("pedestal", "table"))
    parser.add_argument("--config-yaml", default=None)
    parser.add_argument(
        "--planning-time", type=float, default=None,
        help="explicit override; default uses planning.totalTime from YAML",
    )
    parser.add_argument(
        "--trajectory-time", type=float, default=None,
        help="explicit override; default uses trajectory.desiredTime from YAML",
    )
    parser.add_argument(
        "--maximum-execution-time", type=float, default=None,
        help=(
            "maximum allowed execution duration per segment; default uses "
            "trajectory.maximumExecutionTime from YAML"
        ),
    )
    parser.add_argument(
        "--speed-scale", type=float, default=None,
        help=(
            "request speed factor: 1.0 keeps configured limits, values below "
            "1.0 slow down, values above 1.0 scale velocity by s and "
            "acceleration by s^2; default is 1.0"
        ),
    )
    parser.add_argument(
        "--random-seed", type=int, default=None,
        help="explicit override; default uses rrt.randomSeed from YAML",
    )
    arguments = parser.parse_args(rospy.myargv(argv=sys.argv)[1:])

    if arguments.poses and arguments.values:
        parser.error("do not mix positional target values with --pose")
    if arguments.poses:
        target_values = arguments.poses
    elif len(arguments.values) == 3:
        target_values = [arguments.values + [0.0, 0.0, 0.0]]
    elif len(arguments.values) == 6:
        target_values = [arguments.values]
    elif len(arguments.values) == 0:
        target_values = None
    else:
        parser.error(
            "provide no target (use YAML), X Y Z, "
            "X Y Z ROLL PITCH YAW, or one or more --pose"
        )
    return arguments, target_values


def main():
    arguments, target_values = _parse_arguments()
    rospy.init_node("plan_e03_target_client")
    config_path = arguments.config_yaml or _default_config_path()
    try:
        request_config = _load_request_config(config_path)
    except Exception as exc:
        rospy.logerr("Cannot load planning request config '%s': %s",
                     config_path, exc)
        return 2

    if target_values is None:
        target_values = request_config["targets"]
        target_source = "config_yaml"
        if not target_values:
            rospy.logerr(
                "No command target and planningRequest.targetPosesWorld is empty")
            return 2
    else:
        target_source = "command_line"
    base_values = (
        arguments.base_pose
        if arguments.base_pose is not None
        else request_config["base_pose"]
    )
    frame_name = arguments.frame or request_config["frame"]
    mounting_mode = (
        arguments.mounting_mode or request_config["mounting_mode"])

    client = actionlib.SimpleActionClient(
        "/rrt_connect_action_server/plan_world_target",
        PlanWorldTargetAction,
    )
    if not client.wait_for_server(rospy.Duration(10.0)):
        rospy.logerr("RRT action server is not available")
        return 1
    goal = PlanWorldTargetGoal()
    goal.base_pose = pose(
        *(base_values + [frame_name])
    )
    targets = [pose(*(values + [frame_name])) for values in target_values]
    goal.target_pose = targets[-1]
    if len(targets) > 1:
        for target in targets:
            goal.target_poses.append(target)
    goal.mounting_mode = mounting_mode
    planning_time = (
        request_config["planning_time"]
        if arguments.planning_time is None else float(arguments.planning_time)
    )
    trajectory_time = (
        request_config["trajectory_time"]
        if arguments.trajectory_time is None else float(arguments.trajectory_time)
    )
    random_seed = (
        request_config["random_seed"]
        if arguments.random_seed is None else int(arguments.random_seed)
    )
    maximum_execution_time = (
        0.0 if arguments.maximum_execution_time is None
        else float(arguments.maximum_execution_time)
    )
    speed_scale = (
        1.0 if arguments.speed_scale is None else float(arguments.speed_scale)
    )
    if (math.isnan(maximum_execution_time)
            or math.isinf(maximum_execution_time)
            or maximum_execution_time < 0.0):
        parser_message = "--maximum-execution-time must be finite and non-negative"
        rospy.logerr(parser_message)
        return 2
    if (math.isnan(speed_scale) or math.isinf(speed_scale)
            or speed_scale <= 0.0):
        rospy.logerr("--speed-scale must be finite and positive")
        return 2
    goal.allowed_computation_time = planning_time
    goal.desired_trajectory_time = trajectory_time
    goal.maximum_execution_time = maximum_execution_time
    goal.speed_scale = speed_scale
    goal.random_seed = random_seed
    goal.return_diagnostics = True
    print("request source={} config={} frame={} base_xyz_rpy_deg={} "
          "target_count={} planning_time={} trajectory_time={} "
          "maximum_execution_time={} speed_scale={} random_seed={}".format(
        target_source, config_path, frame_name,
        [float(value) for value in base_values], len(targets), planning_time,
        trajectory_time,
        ("config" if maximum_execution_time <= 0.0 else maximum_execution_time),
        speed_scale, random_seed,
    ))
    client.send_goal(goal, feedback_cb=feedback_callback)
    wait_seconds = max(
        60.0,
        len(targets) * (float(planning_time) + 5.0),
    )
    if not client.wait_for_result(rospy.Duration(wait_seconds)):
        client.cancel_goal()
        rospy.logerr("Planning timed out after %.1f seconds", wait_seconds)
        return 1
    result = client.get_result()
    if result is None:
        rospy.logerr("Planning action returned no result")
        return 1
    print("success={} message={} targets={} samples={} start_state_source={} "
          "tcp_frame={} tcp_source={}".format(
        result.success, result.message, len(targets),
        len(result.trajectory.points), result.start_state_source,
        getattr(result, "tcp_frame_name", "unknown"),
        getattr(result, "tcp_source", "unknown")))
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
