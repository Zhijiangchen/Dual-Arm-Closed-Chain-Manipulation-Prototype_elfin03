#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Dual-arm relative kinematics converted from the MATLAB helpers."""
from __future__ import absolute_import, division, print_function

import numpy as np
import pinocchio as pin

from .kinematics_utils import as_vector, se3_to_matrix


def skew3(vector):
    x, y, z = as_vector(vector, "vector", 3)
    return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def so3_log(rotation):
    rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
    cosine = min(1.0, max(-1.0, (float(np.trace(rotation)) - 1.0) / 2.0))
    theta = float(np.arccos(cosine))
    scale = 0.5 if theta < 1.0e-8 else theta / (2.0 * np.sin(theta))
    skew = scale * (rotation - rotation.T)
    return np.asarray([skew[2, 1], skew[0, 2], skew[1, 0]])


def relative_pose_error(actual, desired):
    actual = np.asarray(actual, dtype=float).reshape(4, 4)
    desired = np.asarray(desired, dtype=float).reshape(4, 4)
    translation = actual[0:3, 3] - desired[0:3, 3]
    rotation = so3_log(np.dot(actual[0:3, 0:3], desired[0:3, 0:3].T))
    return np.concatenate((translation, rotation))


def _world_aligned_reference():
    if hasattr(pin, "ReferenceFrame"):
        return pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    return pin.LOCAL_WORLD_ALIGNED


def jacobian_vw(robot, q, frame_name):
    q = as_vector(q, "q", robot.model.nq)
    data = robot.model.createData()
    frame_id = int(robot.model.getFrameId(str(frame_name)))
    try:
        jacobian = pin.computeFrameJacobian(
            robot.model, data, q, frame_id, _world_aligned_reference()
        )
    except (AttributeError, TypeError):
        # Pinocchio 2.x (ROS Melodic) compatibility path.
        pin.computeJointJacobians(robot.model, data, q)
        pin.updateFramePlacements(robot.model, data)
        jacobian = pin.getFrameJacobian(
            robot.model, data, frame_id, _world_aligned_reference()
        )
    jacobian = np.asarray(jacobian, dtype=float)
    # Pinocchio Motion/Jacobian convention already is [linear; angular], which
    # is exactly the [v; w] convention used by dualRelativeKinematics.m.
    return jacobian


def virtual_base_relative_pose(robot, q, left_ee, right_ee):
    q = as_vector(q, "q", robot.model.nq)
    world_left = robot.world_frame_placement(q, left_ee)
    world_right = robot.world_frame_placement(q, right_ee)
    left_right = world_left.inverse() * world_right
    matrix = se3_to_matrix(left_right)
    return matrix, matrix[0:3, 0:3].copy(), matrix[0:3, 3].copy()


def dual_relative_kinematics(robot, q, left_ee, right_ee):
    q = as_vector(q, "q", robot.model.nq)
    model = robot.model
    data = robot.data
    left_frame_id = int(model.getFrameId(str(left_ee)))
    right_frame_id = int(model.getFrameId(str(right_ee)))
    # The MATLAB dualRelativeKinematics call evaluates both TCP placements and
    # both Jacobians for one q.  Share that common Pinocchio pass instead of
    # running four independent FK/Jacobian passes and allocating two Data
    # objects per call; the returned matrices and equations remain unchanged.
    pin.computeJointJacobians(model, data, q)
    pin.updateFramePlacements(model, data)
    model_left = data.oMf[left_frame_id].copy()
    model_right = data.oMf[right_frame_id].copy()
    world_left = robot.world_M_model * model_left
    world_right = robot.world_M_model * model_right
    reference = _world_aligned_reference()
    left_jacobian = np.asarray(
        pin.getFrameJacobian(model, data, left_frame_id, reference),
        dtype=float).copy()
    right_jacobian = np.asarray(
        pin.getFrameJacobian(model, data, right_frame_id, reference),
        dtype=float).copy()
    left_matrix = se3_to_matrix(world_left)
    right_matrix = se3_to_matrix(world_right)
    offset = right_matrix[0:3, 3] - left_matrix[0:3, 3]
    gamma = np.zeros((6, 6), dtype=float)
    gamma[0:3, 3:6] = skew3(offset)
    rotation = left_matrix[0:3, 0:3].T
    omega = np.zeros((6, 6), dtype=float)
    omega[0:3, 0:3] = rotation
    omega[3:6, 3:6] = rotation
    relative_jacobian = np.dot(
        omega, np.dot(gamma - np.eye(6), left_jacobian) + right_jacobian
    )
    relative = se3_to_matrix(world_left.inverse() * world_right)
    return relative, relative_jacobian, left_matrix, right_matrix, left_jacobian, right_jacobian


# MATLAB compatibility aliases.
dualRelativeKinematics = dual_relative_kinematics
relativePoseError = relative_pose_error
virtual_base_relative_pose = virtual_base_relative_pose
getJacobianVW = jacobian_vw
so3Log = so3_log
