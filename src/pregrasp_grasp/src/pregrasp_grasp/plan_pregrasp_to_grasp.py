#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One-to-one Python/Pinocchio conversion of plan_pregrasp_to_grasp.m."""
from __future__ import absolute_import, division, print_function

import math
import time
import numpy as np

from dual_elfin03_planner.config_node import ConfigNode
from dual_elfin03_planner.elfin03_fk import rm75_fk
from dual_elfin03_planner.relative_kinematics import dual_relative_kinematics
from dual_elfin03_planner.rrt_StateValid import RRT_StateValid
from dual_elfin03_planner.rrt_ValidatePath import RRT_ValidatePath

from .align_dual_joint6_world_x import align_dual_joint6_world_x
from .math_utils import (
    master_slave_coordinator, pose_error_current_desired,
    quintic_scaling, relative_pose_error, relative_twist_from_absolute,
)
from .validation_environment import validation_obstacle_with_allowed_contacts


def _node(value):
    if value is None:
        return ConfigNode()
    return value.copy() if isinstance(value, ConfigNode) else ConfigNode.from_mapping(value)


def _translation_z(distance):
    transform = np.eye(4)
    transform[2, 3] = float(distance)
    return transform


def fill_planner_defaults(cfg, options):
    options = _node(options)
    defaults = {
        "sampleTime": cfg.controlPeriod,
        "approachDistance": 0.02, "approachDuration": 2.0,
        "minimumAlignmentDuration": 0.50,
        "alignmentDurationSafetyFactor": 1.10,
        "worldXAxis": [0.0, 1.0, 0.0],
        "finiteDifferenceStep": 1.0e-6,
        "alignmentAngleTolerance": math.radians(0.05),
        "minimumProjectionNorm": 1.0e-8,
        "minimumJointSensitivity": 0.25,
        "positionTolerance": 2.0e-5,
        "orientationTolerance": math.radians(0.05),
        "dlsLambdaAbsolute": 2.0e-3, "dlsLambdaRelative": 2.0e-3,
        "nullSpaceGain": 1.0e-3,
        "absolutePathFeedbackGain": np.diag([10, 10, 10, 8, 8, 8]),
        "relativePathFeedbackGain": np.diag([10, 10, 10, 8, 8, 8]),
        "maximumPathIntegrationStep": 0.005,
        "pathSecondDerivativeStep": 1.0e-4,
        "validateCollision": True, "validationTimeBudget": 120.0,
        "allowHarvestToolContact": True,
        "contactObjectName": "harvest_object",
        "allowedContactBodyNames": [cfg.leftToolBodyName, cfg.rightToolBodyName],
        "velocityTolerance": 1.0e-7, "accelerationTolerance": 1.0e-6,
        "visualizationViewAngle": cfg.visualization.viewAngle,
    }
    for name, value in defaults.items():
        if not hasattr(options, name):
            setattr(options, name, value)
    positive = (
        "sampleTime", "approachDuration",
        "minimumAlignmentDuration", "alignmentDurationSafetyFactor",
        "finiteDifferenceStep", "alignmentAngleTolerance",
        "minimumProjectionNorm", "minimumJointSensitivity",
        "positionTolerance", "orientationTolerance", "dlsLambdaAbsolute",
        "dlsLambdaRelative", "maximumPathIntegrationStep",
        "pathSecondDerivativeStep", "validationTimeBudget")
    for name in positive:
        value = float(getattr(options, name))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("options.{} must be finite positive.".format(name))
    if not np.isfinite(options.approachDistance) or options.approachDistance == 0:
        raise ValueError('approachDistance must be finite and nonzero')
    if float(options.nullSpaceGain) < 0.0:
        raise ValueError("options.nullSpaceGain must be non-negative.")
    if not isinstance(options.allowHarvestToolContact, (bool, np.bool_)):
        raise ValueError("options.allowHarvestToolContact must be a Boolean scalar.")
    for name in ("absolutePathFeedbackGain", "relativePathFeedbackGain"):
        matrix = np.asarray(getattr(options, name), dtype=float)
        if matrix.shape != (6, 6) or not np.all(np.isfinite(matrix)):
            raise ValueError("options.{} must be a finite 6x6 matrix.".format(name))
        setattr(options, name, matrix)
    axis = np.asarray(options.worldXAxis, dtype=float).reshape(-1)
    if axis.size != 3 or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) <= np.finfo(float).eps:
        raise ValueError("options.worldXAxis must be a finite nonzero 3-vector.")
    options.worldXAxis = axis / np.linalg.norm(axis)
    options.allowedContactBodyNames = [str(value) for value in options.allowedContactBodyNames]
    options.contactObjectName = str(options.contactObjectName)
    if (not options.contactObjectName or
            any(not value for value in options.allowedContactBodyNames)):
        raise ValueError("Allowed contact object/body names must not be empty.")
    view_angle = np.asarray(options.visualizationViewAngle, dtype=float).reshape(-1)
    if view_angle.size != 2 or not np.all(np.isfinite(view_angle)):
        raise ValueError(
            "options.visualizationViewAngle must be finite [azimuth,elevation].")
    options.visualizationViewAngle = view_angle
    return options


def _initial_result(q_pregrasp, options):
    return ConfigNode.from_mapping({
        "success": False, "reason": "not_started", "computationTime": float("nan"),
        "time": np.zeros(0), "q": np.zeros((0, 12)),
        "dq": np.zeros((0, 12)), "ddq": np.zeros((0, 12)),
        "qPregrasp": q_pregrasp.copy(), "qAligned": np.zeros(0),
        "qGrasp": np.zeros(0), "alignmentReport": None,
        "approachReport": None, "constraintReport": None,
        "pathValidation": None, "allowedContactPairs": [], "options": options,
    })


def _alignment_trajectory(cfg, q_start, q_goal, options):
    delta = q_goal - q_start
    if np.max(np.abs(delta)) <= float(options.alignmentAngleTolerance):
        return (np.asarray([0.0]), q_start.reshape(1, -1),
                np.zeros((1, int(cfg.nq))), np.zeros((1, int(cfg.nq))))
    maximum_velocity_factor = 1.875
    maximum_acceleration_factor = 10.0 * math.sqrt(3.0) / 3.0
    velocity_duration = np.max(maximum_velocity_factor * np.abs(delta) / cfg.qdPlanMax)
    acceleration_duration = np.max(np.sqrt(
        maximum_acceleration_factor * np.abs(delta) / cfg.qddSoftMax))
    duration = float(options.alignmentDurationSafetyFactor) * max(
        float(options.minimumAlignmentDuration), velocity_duration, acceleration_duration)
    duration = math.ceil(duration / float(options.sampleTime)) * float(options.sampleTime)
    time_values = np.arange(0.0, duration + 0.5*float(options.sampleTime), float(options.sampleTime))
    q = np.zeros((time_values.size, int(cfg.nq)))
    dq = np.zeros_like(q); ddq = np.zeros_like(q)
    for index, value in enumerate(time_values):
        scale, velocity, acceleration = quintic_scaling(value, duration)
        q[index] = q_start + scale * delta
        dq[index] = velocity * delta
        ddq[index] = acceleration * delta
    return time_values, q, dq, ddq


def _dual_kinematics(cfg, q):
    return dual_relative_kinematics(
        cfg.robot, np.asarray(q, dtype=float).reshape(-1),
        cfg.leftEEName, cfg.rightEEName)


def _path_derivative(cfg, s_value, q, left_start, right_start,
                     left_twist, right_twist, options):
    left_desired = np.dot(left_start, _translation_z(options.approachDistance*s_value))
    right_desired = np.dot(right_start, _translation_z(options.approachDistance*s_value))
    relative_desired = np.linalg.solve(left_desired, right_desired)
    relative, relative_jacobian, left_actual, _, left_jacobian, _ = _dual_kinematics(cfg, q)
    left_error = pose_error_current_desired(left_actual, left_desired)
    relative_error = relative_pose_error(relative, relative_desired)
    relative_twist = relative_twist_from_absolute(
        left_desired, right_desired, left_twist, right_twist)
    left_command = left_twist - np.dot(options.absolutePathFeedbackGain, left_error)
    relative_command = relative_twist - np.dot(options.relativePathFeedbackGain, relative_error)
    return master_slave_coordinator(
        left_jacobian, relative_jacobian, left_command, relative_command,
        q, cfg.qPlanMin, cfg.qPlanMax, options.dlsLambdaAbsolute,
        options.dlsLambdaRelative, options.nullSpaceGain)


def _integrate_interval(cfg, q_start, s_start, s_end, left_start, right_start,
                        left_twist, right_twist, options):
    delta = float(s_end - s_start)
    substeps = max(1, int(math.ceil(abs(delta) / float(options.maximumPathIntegrationStep))))
    step = delta / float(substeps)
    current = np.asarray(q_start, dtype=float).reshape(12).copy()
    current_s = float(s_start)
    report = ConfigNode.from_mapping({"success": True, "reason": "success"})
    for _ in range(substeps):
        k1 = _path_derivative(cfg, current_s, current, left_start, right_start, left_twist, right_twist, options)
        k2 = _path_derivative(cfg, current_s+0.5*step, current+0.5*step*k1, left_start, right_start, left_twist, right_twist, options)
        k3 = _path_derivative(cfg, current_s+0.5*step, current+0.5*step*k2, left_start, right_start, left_twist, right_twist, options)
        k4 = _path_derivative(cfg, current_s+step, current+step*k3, left_start, right_start, left_twist, right_twist, options)
        current += step * (k1 + 2.0*k2 + 2.0*k3 + k4) / 6.0
        current_s += step
        if not np.all(np.isfinite(current)):
            report.success = False; report.reason = "nonfinite_configuration"; return current, report
        if np.any(current < cfg.qPlanMin) or np.any(current > cfg.qPlanMax):
            report.success = False; report.reason = "joint_position_limit_violation"; return current, report
    return current, report


def _path_second_derivative(cfg, s_value, q, first_derivative, left_start,
                            right_start, left_twist, right_twist, options):
    step = float(options.pathSecondDerivativeStep)
    args = (left_start, right_start, left_twist, right_twist, options)
    if s_value >= step and s_value <= 1.0-step:
        plus = _path_derivative(cfg, s_value+step, q+step*first_derivative, *args)
        minus = _path_derivative(cfg, s_value-step, q-step*first_derivative, *args)
        return (plus-minus)/(2.0*step)
    if s_value < step:
        one = _path_derivative(cfg, s_value+step, q+step*first_derivative, *args)
        two = _path_derivative(cfg, s_value+2.0*step, q+2.0*step*first_derivative, *args)
        return (-3.0*first_derivative+4.0*one-two)/(2.0*step)
    one = _path_derivative(cfg, s_value-step, q-step*first_derivative, *args)
    two = _path_derivative(cfg, s_value-2.0*step, q-2.0*step*first_derivative, *args)
    return (3.0*first_derivative-4.0*one+two)/(2.0*step)


def _cartesian_approach(cfg, q_aligned, options, progress_callback=None):
    sample_time = float(options.sampleTime)
    duration = math.ceil(float(options.approachDuration)/sample_time)*sample_time
    time_values = np.arange(0.0, duration+0.5*sample_time, sample_time)
    count = time_values.size
    start_fk = rm75_fk(cfg, q_aligned)
    left_start = start_fk.TWorldLeftTCP; right_start = start_fk.TWorldRightTCP
    q = np.zeros((count, int(cfg.nq))); q[0] = q_aligned
    dq = np.zeros_like(q); ddq = np.zeros_like(q)
    path_position = np.zeros(count); path_velocity = np.zeros(count); path_acceleration = np.zeros(count)
    q_path_derivative = np.zeros_like(q); q_path_second = np.zeros_like(q)
    desired_left = np.repeat(np.eye(4)[:, :, None], count, axis=2)
    desired_right = np.repeat(np.eye(4)[:, :, None], count, axis=2)
    position_errors = np.full((count, 2), np.nan); orientation_errors = np.full((count, 2), np.nan)
    position_errors[0] = 0.0; orientation_errors[0] = 0.0
    data = ConfigNode.from_mapping({"success": False, "reason": "not_started"})
    left_twist = np.concatenate((float(options.approachDistance)*left_start[:3, 2], np.zeros(3)))
    right_twist = np.concatenate((float(options.approachDistance)*right_start[:3, 2], np.zeros(3)))
    for index, value in enumerate(time_values):
        path_position[index], path_velocity[index], path_acceleration[index] = quintic_scaling(value, duration)
        advance = float(options.approachDistance)*path_position[index]
        desired_left[:, :, index] = np.dot(left_start, _translation_z(advance))
        desired_right[:, :, index] = np.dot(right_start, _translation_z(advance))
        if index == 0:
            continue
        q[index], integration = _integrate_interval(
            cfg, q[index-1], path_position[index-1], path_position[index],
            left_start, right_start, left_twist, right_twist, options)
        if not integration.success:
            data.reason = "path_integration_failed_at_sample_{}:{}".format(index+1, integration.reason)
            data.failedSample = index+1
            data.desiredLeftTransforms = desired_left[:, :, :index+1]
            data.desiredRightTransforms = desired_right[:, :, :index+1]
            return time_values, q, dq, ddq, data
        if (progress_callback is not None and
                (index == count-1 or index % max(1, count//10) == 0)):
            progress_callback(
                "cartesian_rk4_integration",
                0.35+0.17*float(index)/float(max(1, count-1)))
    if progress_callback is not None:
        progress_callback("cartesian_chain_rule_derivatives", 0.52)
    for index in range(count):
        first = _path_derivative(cfg, path_position[index], q[index], left_start, right_start, left_twist, right_twist, options)
        second = _path_second_derivative(cfg, path_position[index], q[index], first, left_start, right_start, left_twist, right_twist, options)
        q_path_derivative[index] = first; q_path_second[index] = second
        dq[index] = first*path_velocity[index]
        ddq[index] = second*path_velocity[index]**2 + first*path_acceleration[index]
        _, _, left_actual, right_actual, _, _ = _dual_kinematics(cfg, q[index])
        left_error = pose_error_current_desired(left_actual, desired_left[:, :, index])
        right_error = pose_error_current_desired(right_actual, desired_right[:, :, index])
        position_errors[index] = [np.linalg.norm(left_error[:3]), np.linalg.norm(right_error[:3])]
        orientation_errors[index] = [np.linalg.norm(left_error[3:]), np.linalg.norm(right_error[3:])]
        if (progress_callback is not None and
                (index == count-1 or index % max(1, count//10) == 0)):
            progress_callback(
                "cartesian_chain_rule_derivatives",
                0.52+0.18*float(index)/float(max(1, count-1)))
    dq[[0, -1]] = 0.0; ddq[[0, -1]] = 0.0
    final_fk = rm75_fk(cfg, q[-1])
    data.update(ConfigNode.from_mapping({
        "success": True, "reason": "success", "distance": options.approachDistance,
        "duration": duration, "TWorldLeftStart": left_start,
        "TWorldRightStart": right_start, "TWorldLeftGoal": desired_left[:, :, -1],
        "TWorldRightGoal": desired_right[:, :, -1],
        "TWorldLeftFinal": final_fk.TWorldLeftTCP,
        "TWorldRightFinal": final_fk.TWorldRightTCP,
        "desiredLeftTransforms": desired_left, "desiredRightTransforms": desired_right,
        "positionErrors": position_errors, "orientationErrors": orientation_errors,
        "pathPosition": path_position, "pathVelocity": path_velocity,
        "pathAcceleration": path_acceleration, "qPathDerivative": q_path_derivative,
        "qPathSecondDerivative": q_path_second,
        "pathIntegrationMethod": "RK4_in_path_parameter_s",
        "derivativeMethod": "dq=q_s*sd; ddq=q_ss*sd^2+q_s*sdd",
        "maximumPositionError": np.max(position_errors, axis=0),
        "maximumOrientationError": np.max(orientation_errors, axis=0),
        "finalPositionError": position_errors[-1],
        "finalOrientationError": orientation_errors[-1],
    }))
    if np.any(data.maximumPositionError > float(options.positionTolerance)):
        data.success = False; data.reason = "cartesian_position_tracking_error_exceeds_tolerance"
    elif np.any(data.maximumOrientationError > float(options.orientationTolerance)):
        data.success = False; data.reason = "cartesian_orientation_tracking_error_exceeds_tolerance"
    return time_values, q, dq, ddq, data


def _constraint_report(cfg, q, dq, ddq, options):
    lower = float(np.max(cfg.qPlanMin.reshape(1, -1)-q))
    upper = float(np.max(q-cfg.qPlanMax.reshape(1, -1)))
    velocity_ratio = float(np.max(np.abs(dq)/cfg.qdPlanMax.reshape(1, -1)))
    acceleration_ratio = float(np.max(np.abs(ddq)/cfg.qddSoftMax.reshape(1, -1)))
    return ConfigNode.from_mapping({
        "positionFeasible": lower <= 0.0 and upper <= 0.0,
        "velocityFeasible": velocity_ratio <= 1.0+float(options.velocityTolerance),
        "accelerationFeasible": acceleration_ratio <= 1.0+float(options.accelerationTolerance),
        "boundaryConditionsSatisfied": np.max(np.abs(dq[[0, -1]])) <= 1.0e-10 and np.max(np.abs(ddq[[0, -1]])) <= 1.0e-10,
        "maximumPositionLowerViolation": max(0.0, lower),
        "maximumPositionUpperViolation": max(0.0, upper),
        "maximumVelocityRatio": velocity_ratio,
        "maximumAccelerationRatio": acceleration_ratio,
        "maximumVelocity": np.max(np.abs(dq), axis=0),
        "maximumAcceleration": np.max(np.abs(ddq), axis=0),
    })


def _concatenate_desired(alignment_q, cfg, approach, left=True):
    alignment = np.repeat(np.eye(4)[:, :, None], alignment_q.shape[0], axis=2)
    for index, configuration in enumerate(alignment_q):
        fk = rm75_fk(cfg, configuration)
        alignment[:, :, index] = fk.TWorldLeftTCP if left else fk.TWorldRightTCP
    return approach if alignment_q.shape[0] == 1 else np.concatenate((alignment, approach[:, :, 1:]), axis=2)


def plan_pregrasp_to_grasp(cfg, obstacle, q_pregrasp, options=None,
                           progress_callback=None):
    # PLAN_PREGRASP_TO_GRASP 生成Elfin3双臂预抓取到抓取的12关节控制参考。
    options = fill_planner_defaults(cfg, options)
    q_pregrasp = np.asarray(q_pregrasp, dtype=float).reshape(-1)
    if q_pregrasp.size != int(cfg.nq) or not np.all(np.isfinite(q_pregrasp)):
        raise ValueError("qPregrasp must be a finite 1 x {} vector.".format(cfg.nq))
    if int(obstacle.nq) != int(cfg.nq):
        raise ValueError("obstacle.nq differs from cfg.nq.")
    initial_obstacle = obstacle
    if options.approachDistance < 0 and options.allowHarvestToolContact:
        initial_obstacle = validation_obstacle_with_allowed_contacts(obstacle,
            [[name, options.contactObjectName] for name in options.allowedContactBodyNames])
    valid, detail = RRT_StateValid(q_pregrasp, initial_obstacle)
    if not valid:
        # Diagnostic-only audit: never turn a rejected state into an accepted one.
        # Disable collision-only early exit to enumerate the remaining pairs.
        audit = validation_obstacle_with_allowed_contacts(initial_obstacle,
            getattr(initial_obstacle, 'allowedEnvironmentContactPairs', []))
        audit.computeMinimumDistances = True
        _, audit_detail = RRT_StateValid(q_pregrasp, audit)
        raise ValueError(
            "Invalid {} configuration: {}; colliding_pairs={}; "
            "allowed_pairs={}; filtered_contacts={}; q_rad={}.".format(
                'retreat start' if options.approachDistance < 0 else 'pregrasp',
                detail.reason, getattr(audit_detail, 'collidingEnvironmentPairs', []),
                getattr(initial_obstacle, 'allowedEnvironmentContactPairs', []),
                getattr(audit_detail, 'allowedEnvironmentContactPairsRemoved', []),
                q_pregrasp.tolist()))
    result = _initial_result(q_pregrasp, options)
    started = time.time()

    def progress(stage, value):
        if progress_callback is not None:
            progress_callback(str(stage), float(value))

    # 1. 仅转动左右joint_6完成工具滚转对准。
    alignment_options = {
        "worldXAxis": options.worldXAxis,
        "finiteDifferenceStep": options.finiteDifferenceStep,
        "angleTolerance": options.alignmentAngleTolerance,
        "minimumProjectionNorm": options.minimumProjectionNorm,
        "minimumJointSensitivity": options.minimumJointSensitivity,
    }
    if getattr(options, 'preserveOrientation', False):
        q_aligned = q_pregrasp.copy()
        alignment_report = ConfigNode.from_mapping({'success': True, 'reason': 'orientation_preserved'})
    else:
        q_aligned, alignment_report = align_dual_joint6_world_x(cfg, q_pregrasp, alignment_options)
    progress("joint6_alignment_complete", 0.30)
    result.qAligned = q_aligned; result.alignmentReport = alignment_report
    if not alignment_report.success:
        result.reason = alignment_report.reason; result.computationTime = time.time()-started; return result
    alignment_time, alignment_q, alignment_dq, alignment_ddq = _alignment_trajectory(cfg, q_pregrasp, q_aligned, options)

    # 2. 沿左右TCP局部+Z生成五次时间标度直线接近轨迹。
    progress("cartesian_rk4_integration", 0.35)
    approach_time, approach_q, approach_dq, approach_ddq, approach = _cartesian_approach(
        cfg, q_aligned, options, progress_callback=progress)
    progress("cartesian_derivatives_complete", 0.70)
    if not approach.success:
        result.reason = approach.reason; result.approachReport = approach
        result.computationTime = time.time()-started; return result

    # 3. 合并两个阶段的解析速度、加速度参考。
    if alignment_time.size == 1:
        output_time, q, dq, ddq, alignment_end = approach_time, approach_q, approach_dq, approach_ddq, 0
    else:
        output_time = np.concatenate((alignment_time, alignment_time[-1]+approach_time[1:]))
        q = np.vstack((alignment_q, approach_q[1:])); dq = np.vstack((alignment_dq, approach_dq[1:])); ddq = np.vstack((alignment_ddq, approach_ddq[1:])); alignment_end = alignment_q.shape[0]-1
    dq[[0, -1]] = 0.0; ddq[[0, -1]] = 0.0

    # 4. 轨迹约束与碰撞复检。
    constraints = _constraint_report(cfg, q, dq, ddq, options)
    allowed_pairs = []
    if bool(options.allowHarvestToolContact):
        allowed_pairs = [[name, options.contactObjectName] for name in options.allowedContactBodyNames]
    validation_obstacle = validation_obstacle_with_allowed_contacts(
        obstacle, allowed_pairs)
    if bool(options.validateCollision):
        progress("full_path_collision_validation", 0.75)
        collision_free, path_validation = RRT_ValidatePath(q, validation_obstacle, options.validationTimeBudget)
    else:
        collision_free = True
        path_validation = ConfigNode.from_mapping({"reason": "validation_disabled", "numberOfNodes": q.shape[0]})

    result.update(ConfigNode.from_mapping({
        "time": output_time, "q": q, "dq": dq, "ddq": ddq,
        "qGrasp": q[-1].copy(), "alignmentEndIndex": alignment_end+1,
        "alignmentEndPythonIndex": alignment_end, "approachStartIndex": alignment_end+1,
        "alignmentTime": alignment_time, "approachTime": approach_time,
        "alignmentQ": alignment_q, "approachQ": approach_q,
        "approachReport": approach, "constraintReport": constraints,
        "pathValidation": path_validation, "allowedContactPairs": allowed_pairs,
        "desiredLeftTransforms": _concatenate_desired(alignment_q, cfg, approach.desiredLeftTransforms, True),
        "desiredRightTransforms": _concatenate_desired(alignment_q, cfg, approach.desiredRightTransforms, False),
    }))
    all_constraints = (constraints.positionFeasible and constraints.velocityFeasible and
                       constraints.accelerationFeasible and constraints.boundaryConditionsSatisfied)
    result.success = bool(all_constraints and collision_free)
    if not constraints.positionFeasible: result.reason = "joint_position_limit_violation"
    elif not constraints.velocityFeasible: result.reason = "joint_velocity_limit_violation"
    elif not constraints.accelerationFeasible: result.reason = "joint_acceleration_limit_violation"
    elif not constraints.boundaryConditionsSatisfied: result.reason = "trajectory_boundary_condition_violation"
    elif not collision_free: result.reason = "path_collision_validation_failed:"+str(path_validation.reason)
    else: result.reason = "success"
    result.computationTime = time.time()-started
    progress("stage2_complete", 0.90)
    return result


# MATLAB compatibility aliases.
planPregraspToGrasp = plan_pregrasp_to_grasp
fillPlannerDefaults = fill_planner_defaults
