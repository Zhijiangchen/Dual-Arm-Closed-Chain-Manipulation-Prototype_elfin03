#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Direct translations of the small MATLAB pregrasp/grasp math helpers."""
from __future__ import absolute_import, division, print_function

import numpy as np


def skew3(vector):
    # SKEW3 返回满足skew3(r)*v=cross(r,v)的3×3反对称矩阵。
    x_value, y_value, z_value = np.asarray(vector, dtype=float).reshape(3)
    return np.asarray([
        [0.0, -z_value, y_value],
        [z_value, 0.0, -x_value],
        [-y_value, x_value, 0.0],
    ])


def so3_log(rotation):
    # SO3LOG 将SO(3)旋转矩阵映射为三维旋转向量。
    rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
    cosine = min(1.0, max(-1.0, (float(np.trace(rotation))-1.0)/2.0))
    theta = float(np.arccos(cosine))
    scale = 0.5 if theta < 1.0e-8 else theta/(2.0*np.sin(theta))
    skew = scale*(rotation-rotation.T)
    return np.asarray([skew[2, 1], skew[0, 2], skew[1, 0]])


def dls_pinv(jacobian, damping):
    # DLSPINV 计算阻尼最小二乘广义逆。
    jacobian = np.asarray(jacobian, dtype=float)
    damping = float(damping)
    if jacobian.ndim != 2 or not np.all(np.isfinite(jacobian)):
        raise ValueError("J must be a finite two-dimensional matrix.")
    if not np.isfinite(damping) or damping < 0.0:
        raise ValueError("lambda must be finite and non-negative.")
    rows = jacobian.shape[0]
    matrix = np.dot(jacobian, jacobian.T) + damping ** 2 * np.eye(rows)
    return np.dot(jacobian.T, np.linalg.solve(matrix, np.eye(rows)))


def pose_error_current_desired(actual, desired):
    # POSEERRORCURRENTDESIRED 计算绝对位姿误差[current-desired]。
    actual = np.asarray(actual, dtype=float).reshape(4, 4)
    desired = np.asarray(desired, dtype=float).reshape(4, 4)
    position_error = actual[:3, 3] - desired[:3, 3]
    rotation_error = so3_log(np.dot(actual[:3, :3], desired[:3, :3].T))
    return np.concatenate((position_error, rotation_error))


def relative_pose_error(actual, desired):
    # RELATIVEPOSEERROR 与绝对误差保持相同[current-desired]定义。
    return pose_error_current_desired(actual, desired)


def relative_twist_from_absolute(left, right, left_twist, right_twist):
    # RELATIVETWISTFROMABSOLUTE 将左右绝对twist转换为左TCP系相对twist。
    left = np.asarray(left, dtype=float).reshape(4, 4)
    right = np.asarray(right, dtype=float).reshape(4, 4)
    left_twist = np.asarray(left_twist, dtype=float).reshape(6)
    right_twist = np.asarray(right_twist, dtype=float).reshape(6)
    offset = right[:3, 3] - left[:3, 3]
    gamma = np.zeros((6, 6), dtype=float)
    gamma[:3, 3:] = skew3(offset)
    rotation = left[:3, :3].T
    omega = np.zeros((6, 6), dtype=float)
    omega[:3, :3] = rotation
    omega[3:, 3:] = rotation
    return np.dot(omega, np.dot(gamma - np.eye(6), left_twist) + right_twist)


def master_slave_coordinator(
        absolute_jacobian, relative_jacobian,
        absolute_command, relative_command,
        q, q_min, q_max, lambda_absolute, lambda_relative, null_gain):
    # MASTERSLAVECOORDINATOR 左主臂绝对任务与双臂相对任务分层协调。
    absolute_jacobian = np.asarray(absolute_jacobian, dtype=float)
    relative_jacobian = np.asarray(relative_jacobian, dtype=float)
    absolute_command = np.asarray(absolute_command, dtype=float).reshape(6)
    relative_command = np.asarray(relative_command, dtype=float).reshape(6)
    q = np.asarray(q, dtype=float).reshape(12)
    q_min = np.asarray(q_min, dtype=float).reshape(12)
    q_max = np.asarray(q_max, dtype=float).reshape(12)

    # 1-2. 主臂 Jacobian 与第一任务。
    left_jacobian = absolute_jacobian[:, :6]
    left_inverse = dls_pinv(left_jacobian, lambda_absolute)
    left_velocity = np.dot(left_inverse, absolute_command)
    primary_velocity = np.concatenate((left_velocity, np.zeros(6)))

    # 3. 主臂精确零空间。
    left_null = np.eye(6) - np.dot(np.linalg.pinv(left_jacobian), left_jacobian)
    primary_projector = np.zeros((12, 12), dtype=float)
    primary_projector[:6, :6] = left_null
    primary_projector[6:, 6:] = np.eye(6)

    # 4. 相对任务。
    projected_relative = np.dot(relative_jacobian, primary_projector)
    residual = relative_command - np.dot(relative_jacobian, primary_velocity)
    eta = np.dot(dls_pinv(projected_relative, lambda_relative), residual)
    first_two_tasks = primary_velocity + np.dot(primary_projector, eta)

    # 5-6. 联合零空间与关节限位梯度。
    master_jacobian = np.hstack((left_jacobian, np.zeros((6, 6))))
    combined_jacobian = np.vstack((master_jacobian, relative_jacobian))
    combined_null = np.eye(12) - np.dot(
        np.linalg.pinv(combined_jacobian), combined_jacobian)
    midpoint = 0.5 * (q_min + q_max)
    half_range = 0.5 * (q_max - q_min)
    gradient = (q - midpoint) / np.square(half_range)
    third_task = np.dot(combined_null, -float(null_gain) * gradient)

    # 7. 最终速度。
    return first_two_tasks + third_task


def quintic_scaling(time_value, duration):
    # QUINTICSCALING 返回起止速度、加速度均为0的五次时间标度。
    time_value = float(time_value)
    duration = float(duration)
    if not np.isfinite(time_value) or not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("t must be finite and T must be finite positive.")
    if time_value <= 0.0:
        return 0.0, 0.0, 0.0
    if time_value >= duration:
        return 1.0, 0.0, 0.0
    tau = time_value / duration
    position = 10.0*tau**3 - 15.0*tau**4 + 6.0*tau**5
    velocity = (30.0*tau**2 - 60.0*tau**3 + 30.0*tau**4) / duration
    acceleration = (60.0*tau - 180.0*tau**2 + 120.0*tau**3) / duration**2
    return position, velocity, acceleration


# MATLAB compatibility names.
dlsPinv = dls_pinv
poseErrorCurrentDesired = pose_error_current_desired
relativePoseError = relative_pose_error
relativeTwistFromAbsolute = relative_twist_from_absolute
masterSlaveCoordinator = master_slave_coordinator
quinticScaling = quintic_scaling
