#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Force/position coupling translated from TransportGraspTarget in Simulink."""
from __future__ import absolute_import, division, print_function

import numpy as np


def _inverse_se3(transform):
    transform = np.asarray(transform, dtype=float).reshape(4, 4)
    result = np.eye(4)
    result[:3, :3] = transform[:3, :3].T
    result[:3, 3] = -np.dot(transform[:3, :3].T, transform[:3, 3])
    return result


class TransportBaselineCapture(object):
    """Persistent one-sample baseline capture from TransportBaselineCapture."""
    def __init__(self):
        self.object_pose = np.eye(4); self.object_left = np.eye(4)
        self.object_right = np.eye(4); self.left_right = np.eye(4)
        self.delta = 0.0; self.valid = False

    def step(self, entry, left, right, current_object, delta):
        if entry:
            self.object_pose = np.asarray(current_object, dtype=float).reshape(4, 4).copy()
            left = np.asarray(left, dtype=float).reshape(4, 4)
            right = np.asarray(right, dtype=float).reshape(4, 4)
            inverse_object = _inverse_se3(self.object_pose)
            self.object_left = np.dot(inverse_object, left)
            self.object_right = np.dot(inverse_object, right)
            self.left_right = np.dot(_inverse_se3(left), right)
            self.delta, self.valid = float(delta), True
        return (self.object_pose.copy(), self.object_left.copy(),
                self.object_right.copy(), self.left_right.copy(),
                self.delta, self.valid)


def transport_grasp_target(object_desired, object_twist, object_acceleration,
                           object_left, object_right, delta, delta_initial,
                           delta_velocity, delta_acceleration):
    """Rigid object motion plus the original adaptive compliant correction."""
    object_desired = np.asarray(object_desired, dtype=float).reshape(4, 4)
    left = np.dot(object_desired, np.asarray(object_left, dtype=float).reshape(4, 4))
    right = np.dot(object_desired, np.asarray(object_right, dtype=float).reshape(4, 4))
    left_z, right_z = left[:3, 2].copy(), right[:3, 2].copy()
    relative_delta = float(delta)-float(delta_initial)
    left[:3, 3] += left_z*(relative_delta/2.0)
    right[:3, 3] += right_z*(relative_delta/2.0)
    left_twist = np.asarray(object_twist, dtype=float).reshape(6).copy()
    right_twist = left_twist.copy()
    left_twist[:3] += left_z*(float(delta_velocity)/2.0)
    right_twist[:3] += right_z*(float(delta_velocity)/2.0)
    left_acceleration = np.asarray(object_acceleration, dtype=float).reshape(6).copy()
    right_acceleration = left_acceleration.copy()
    left_acceleration[:3] += left_z*(float(delta_acceleration)/2.0)
    right_acceleration[:3] += right_z*(float(delta_acceleration)/2.0)
    return (left, right, left_twist, right_twist,
            left_acceleration, right_acceleration)
