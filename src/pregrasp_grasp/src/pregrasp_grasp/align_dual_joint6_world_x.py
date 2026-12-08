#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One-to-one conversion of align_dual_joint6_world_x.m."""
from __future__ import absolute_import, division, print_function

import math
import numpy as np

from dual_elfin03_planner.config_node import ConfigNode
from dual_elfin03_planner.elfin03_fk import rm75_fk


def _clamp_unit(value):
    return min(1.0, max(-1.0, float(value)))


def _signed_angle_about_axis(vector_from, vector_to, axis_vector):
    vector_from = np.asarray(vector_from, dtype=float).reshape(3)
    vector_to = np.asarray(vector_to, dtype=float).reshape(3)
    axis_vector = np.asarray(axis_vector, dtype=float).reshape(3)
    vector_from = vector_from / np.linalg.norm(vector_from)
    vector_to = vector_to / np.linalg.norm(vector_to)
    axis_vector = axis_vector / np.linalg.norm(axis_vector)
    return math.atan2(
        float(np.dot(axis_vector, np.cross(vector_from, vector_to))),
        _clamp_unit(np.dot(vector_from, vector_to)))


def _arm_transform(cfg, q, arm_index):
    fk = rm75_fk(cfg, q)
    return fk.TWorldLeftTCP if arm_index == 0 else fk.TWorldRightTCP


def _joint_sensitivity(cfg, q, joint_index, arm_index, local_x, local_z, step):
    signed_step = float(step)
    if q[joint_index] + signed_step > cfg.qPlanMax[joint_index]:
        signed_step = -signed_step
    perturbed = q.copy()
    perturbed[joint_index] += signed_step
    perturbed_x = _arm_transform(cfg, perturbed, arm_index)[:3, 0]
    return _signed_angle_about_axis(local_x, perturbed_x, local_z) / signed_step


def _limited_equivalent(q_current, joint_rotation, q_minimum, q_maximum):
    base = q_current + joint_rotation
    candidates = base + 2.0 * math.pi * np.arange(-2, 3, dtype=float)
    valid = candidates[(candidates >= q_minimum) & (candidates <= q_maximum)]
    if valid.size == 0:
        raise ValueError(
            "align_dual_joint6_world_x:NoLimitedEquivalent: "
            "joint_6 alignment has no equivalent inside planning limits.")
    return float(valid[np.argmin(np.abs(valid - q_current))])


def align_dual_joint6_world_x(cfg, q_pregrasp, options=None):
    # ALIGN_DUAL_JOINT6_WORLD_X 仅转动双臂joint_6，使TCP局部x轴对准世界参考轴。
    options = ConfigNode.from_mapping(options or {})
    defaults = {
        "worldXAxis": [1.0, 0.0, 0.0],
        "finiteDifferenceStep": 1.0e-6,
        "angleTolerance": math.radians(0.05),
        "minimumProjectionNorm": 1.0e-8,
        "minimumJointSensitivity": 0.25,
    }
    for name, value in defaults.items():
        if not hasattr(options, name):
            setattr(options, name, value)

    world_axis = np.asarray(options.worldXAxis, dtype=float).reshape(-1)
    if world_axis.size != 3 or not np.all(np.isfinite(world_axis)) or np.linalg.norm(world_axis) <= np.finfo(float).eps:
        raise ValueError("options.worldXAxis must be a finite nonzero 3-vector.")
    world_axis = world_axis / np.linalg.norm(world_axis)
    q_pregrasp = np.asarray(q_pregrasp, dtype=float).reshape(-1)
    if q_pregrasp.size != int(cfg.nq) or not np.all(np.isfinite(q_pregrasp)):
        raise ValueError("qPregrasp must be a finite 1 x {} vector.".format(cfg.nq))
    if np.any(q_pregrasp < cfg.qPlanMin) or np.any(q_pregrasp > cfg.qPlanMax):
        raise ValueError("qPregrasp exceeds cfg.qPlanMin/cfg.qPlanMax.")

    q_aligned = q_pregrasp.copy()
    joint_indices = [5, 11]  # MATLAB [6,12].
    arm_reports = []
    for arm_index, joint_index in enumerate(joint_indices):
        before = _arm_transform(cfg, q_pregrasp, arm_index)
        local_x = before[:3, 0]
        local_z = before[:3, 2]
        projection = world_axis - local_z * np.dot(local_z, world_axis)
        if np.linalg.norm(projection) <= float(options.minimumProjectionNorm):
            raise ValueError("TCP local z is parallel to the requested world axis.")
        target_x = projection / np.linalg.norm(projection)
        tool_rotation = _signed_angle_about_axis(local_x, target_x, local_z)
        sensitivity = _joint_sensitivity(
            cfg, q_pregrasp, joint_index, arm_index, local_x, local_z,
            float(options.finiteDifferenceStep))
        if abs(sensitivity) < float(options.minimumJointSensitivity):
            raise ValueError("joint_6 does not produce identifiable TCP tool roll.")
        joint_rotation = 0.0 if abs(tool_rotation) <= float(options.angleTolerance) else tool_rotation / sensitivity
        q_aligned[joint_index] = _limited_equivalent(
            q_pregrasp[joint_index], joint_rotation,
            cfg.qPlanMin[joint_index], cfg.qPlanMax[joint_index])
        after = _arm_transform(cfg, q_aligned, arm_index)
        residual = _signed_angle_about_axis(after[:3, 0], target_x, after[:3, 2])
        local_z_change = math.acos(_clamp_unit(np.dot(after[:3, 2], local_z)))
        arm_reports.append(ConfigNode.from_mapping({
            "name": "left" if arm_index == 0 else "right",
            "jointIndex": joint_index + 1,
            "jointPythonIndex": joint_index,
            "signedToolRotation": tool_rotation,
            "jointRotation": q_aligned[joint_index] - q_pregrasp[joint_index],
            "jointSensitivity": sensitivity,
            "residualAngle": residual,
            "localZChange": local_z_change,
            "alreadyAligned": joint_rotation == 0.0,
        }))

    unchanged = [index for index in range(int(cfg.nq)) if index not in joint_indices]
    if np.any(q_aligned[unchanged] != q_pregrasp[unchanged]):
        raise RuntimeError("Alignment changed joints other than joint_6/joint_12.")
    success = all(abs(item.residualAngle) <= float(options.angleTolerance) for item in arm_reports)
    report = ConfigNode.from_mapping({
        "success": success,
        "reason": "success" if success else "joint7_alignment_residual_exceeds_tolerance",
        "qBefore": q_pregrasp.copy(), "qAfter": q_aligned.copy(),
        "changedJointIndices": [6, 12], "changedJointPythonIndices": [5, 11],
        "left": arm_reports[0], "right": arm_reports[1], "options": options,
    })
    return q_aligned, report


alignDualJoint6WorldX = align_dual_joint6_world_x
