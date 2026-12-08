#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""双 Elfin03 计算力矩控制律。

严格对应 Simulink ``Copy_of_elfin3_joint_control_torque``：

    e_q  = q_d  - q(k-1)
    e_dq = dq_d - dq(k-1)
    a_c  = ddq_d + Ksp e_q + Ksd e_dq
    tau  = sat(M(q(k-1)) a_c + C(q(k-1),dq(k-1)) + g(q(k-1)))

其中 Ksp=diag(wn^2)，Ksd=diag(2*zeta*wn)，没有再乘初始化脚本中
仅用于检查的 Jeq。动力学矩阵由调用者使用 Pinocchio 提供。
"""
from __future__ import absolute_import, division, print_function

import numpy as np


def _vector(value, name, size=12):
    result = np.asarray(value, dtype=float).reshape(-1)
    if result.size != int(size) or not np.all(np.isfinite(result)):
        raise ValueError("{} must contain {} finite values.".format(name, size))
    return result


class ComputedTorqueParameters(object):
    def __init__(self, wn, zeta, torque_min, torque_max):
        self.wn = _vector(wn, "wn")
        self.zeta = _vector(zeta, "zeta")
        self.torque_min = _vector(torque_min, "torque_min")
        self.torque_max = _vector(torque_max, "torque_max")
        if np.any(self.wn <= 0.0) or np.any(self.zeta <= 0.0):
            raise ValueError("wn and zeta must be positive.")
        if np.any(self.torque_min >= self.torque_max):
            raise ValueError("Each torque_min must be smaller than torque_max.")
        self.ksp = self.wn ** 2
        self.ksd = 2.0 * self.zeta * self.wn


def compute_computed_torque(
        mass_matrix, nonlinear_effects, q_delayed, dq_delayed,
        q_reference, dq_reference, ddq_reference, parameters):
    """执行 Simulink 的 Sum/Gain/Product/Saturation 原始顺序。"""
    mass_matrix = np.asarray(mass_matrix, dtype=float)
    if mass_matrix.shape != (12, 12) or not np.all(np.isfinite(mass_matrix)):
        raise ValueError("mass_matrix must be a finite 12 x 12 matrix.")
    nonlinear_effects = _vector(nonlinear_effects, "nonlinear_effects")
    q_delayed = _vector(q_delayed, "q_delayed")
    dq_delayed = _vector(dq_delayed, "dq_delayed")
    q_reference = _vector(q_reference, "q_reference")
    dq_reference = _vector(dq_reference, "dq_reference")
    ddq_reference = _vector(ddq_reference, "ddq_reference")

    velocity_error = dq_reference - dq_delayed
    position_error = q_reference - q_delayed
    commanded_acceleration = (
        ddq_reference
        + parameters.ksp * position_error
        + parameters.ksd * velocity_error
    )
    unsaturated_torque = (
        np.dot(mass_matrix, commanded_acceleration) + nonlinear_effects)
    torque = np.minimum(
        np.maximum(unsaturated_torque, parameters.torque_min),
        parameters.torque_max,
    )
    return torque, {
        "position_error": position_error,
        "velocity_error": velocity_error,
        "commanded_acceleration": commanded_acceleration,
        "unsaturated_torque": unsaturated_torque,
        "saturated": np.not_equal(torque, unsaturated_torque),
    }


def validate_trajectory(time_values, q, dq, ddq):
    """对应 init 文件对 time/q/dq/ddq 的全部结构检查。"""
    time_values = np.asarray(time_values, dtype=float).reshape(-1)
    q = np.asarray(q, dtype=float)
    dq = np.asarray(dq, dtype=float)
    ddq = np.asarray(ddq, dtype=float)
    if time_values.size < 1 or not np.all(np.isfinite(time_values)):
        raise ValueError("trajectory time must be non-empty and finite.")
    if time_values.size > 1 and np.any(np.diff(time_values) <= 0.0):
        raise ValueError("trajectory time must be strictly increasing.")
    if q.shape != (time_values.size, 12):
        raise ValueError("q must be N x 12.")
    if dq.shape != q.shape or ddq.shape != q.shape:
        raise ValueError("q, dq and ddq sizes must be identical.")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(dq))
            and np.all(np.isfinite(ddq))):
        raise ValueError("q, dq and ddq must be finite.")
    return time_values, q, dq, ddq


def interpolate_reference(time_values, q, dq, ddq, query_time):
    """复现 From Workspace 的逐通道线性插值和端点保持。"""
    time_values, q, dq, ddq = validate_trajectory(time_values, q, dq, ddq)
    query_time = float(query_time)
    if not np.isfinite(query_time):
        raise ValueError("query_time must be finite.")
    if query_time <= time_values[0] or time_values.size == 1:
        return q[0].copy(), dq[0].copy(), ddq[0].copy()
    if query_time >= time_values[-1]:
        return q[-1].copy(), dq[-1].copy(), ddq[-1].copy()
    upper = int(np.searchsorted(time_values, query_time, side="right"))
    lower = upper - 1
    alpha = ((query_time - time_values[lower])
             / (time_values[upper] - time_values[lower]))
    return tuple(
        values[lower] + alpha * (values[upper] - values[lower])
        for values in (q, dq, ddq)
    )
