#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pre-grasp and grasp pose construction for the dual Elfin03."""
from __future__ import absolute_import, division, print_function

import math
import numpy as np

from .config_node import ConfigNode


def _vector(value, name):
    vector = np.asarray(value, dtype=float).reshape(-1)
    if vector.size != 3 or not np.all(np.isfinite(vector)):
        raise ValueError("{} must contain three finite values.".format(name))
    return vector


def _xyz_rotation(angles):
    x, y, z = _vector(angles, "XYZ Euler")
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    rx = np.asarray([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    ry = np.asarray([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    rz = np.asarray([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)
    return np.dot(np.dot(rx, ry), rz)


def get_pregrasp_grasp_pose(
        xyz_object, rpy_object, d_left, d_right, pregrasp_distance=0.06):
    """Exact geometric conversion of getpregrasp_grasp_pose.m.

    坐标系与 MATLAB 相同：{W} 世界、{O} 物体、{EL}/{ER} 左右 TCP。
    抓取时左右 TCP 分别位于物体局部 +X/-X；预抓取姿态保持不变，
    只沿各自 TCP 局部 -Z 后退 ``dPre``。MATLAB 源码把 ``dPre`` 固定
    为 0.06 m，因此第五个参数仅作为向后兼容扩展，省略时严格取 0.06。
    """
    object_pose = np.eye(4, dtype=float)
    object_pose[0:3, 0:3] = _xyz_rotation(rpy_object)
    object_pose[0:3, 3] = _vector(xyz_object, "xyz_object")
    left_local = np.eye(4, dtype=float)
    right_local = np.eye(4, dtype=float)
    left_local[0:3, 0:3] = _xyz_rotation([0.0, -math.pi / 2.0, 0.0])
    right_local[0:3, 0:3] = _xyz_rotation([0.0, math.pi / 2.0, 0.0])
    left_local[0:3, 3] = [float(d_left), 0.0, 0.0]
    right_local[0:3, 3] = [-float(d_right), 0.0, 0.0]
    left_grasp = np.dot(object_pose, left_local)
    right_grasp = np.dot(object_pose, right_local)
    retreat = np.eye(4, dtype=float)
    retreat[2, 3] = -float(pregrasp_distance)
    pregrasp = ConfigNode.from_mapping({
        "left": np.dot(left_grasp, retreat),
        "right": np.dot(right_grasp, retreat),
    })
    grasp = ConfigNode.from_mapping({
        "left": left_grasp,
        "right": right_grasp,
        "Gleft": left_local,
        "Gright": right_local,
    })
    return object_pose, pregrasp, grasp


getpregrasp_grasp_pose = get_pregrasp_grasp_pose
