# -*- coding: utf-8 -*-
"""对应 MATLAB RRT_SafeCubicBSpline.m。

在已经严格认证的各条关节空间直边内，使用分段共线的三次 B 样条
（每段等价于控制点 [q_i, q_i, q_{i+1}, q_{i+1}] 的三次 Bezier）。

注意：本函数和原 MATLAB 版本一样，复用输入边的认证结果，
不重新调用碰撞检测。若下游在返回的离散采样点间做直线插值，
跨越原始路点的那条插值边仍需另外验证。
"""
from __future__ import absolute_import, division, print_function

import math

import numpy as np

from .config_node import ConfigNode


def _matlab_round_scalar(value):
    """MATLAB round 的标量规则：半整数向远离零的方向舍入。"""
    if value >= 0.0:
        return int(math.floor(value + 0.5))
    return int(math.ceil(value - 0.5))


def _matlab_sample_count(number_of_samples, number_of_segments):
    """对应 MATLAB max(round(numberOfSamples), 12*numberOfSegments+1)。"""
    if number_of_samples is None or np.asarray(number_of_samples).size == 0:
        number_of_samples = 100

    value = np.asarray(number_of_samples, dtype=float)
    if value.size != 1 or not np.isfinite(value.reshape(-1)[0]):
        raise ValueError("number_of_samples must be a finite scalar or empty.")

    rounded = _matlab_round_scalar(float(value.reshape(-1)[0]))
    return max(rounded, 12 * number_of_segments + 1)


def rrt_safe_cubic_bspline(p_strict, number_of_samples=100):
    """对应 MATLAB [PSmooth,splineModel,report] = RRT_SafeCubicBSpline(...).

    参数
    ----
    p_strict : array_like, shape (N, nq)
        每条相邻直边均已严格认证的关节路径。双 Elfin03 时 nq=12。
    number_of_samples : scalar, optional
        与 MATLAB 一致，默认 100；实际采样数至少为 12*(N-1)+1。

    返回
    ----
    smooth : ndarray, shape (sample_count, nq)
    model : ConfigNode
    report : ConfigNode
    """
    path = np.asarray(p_strict, dtype=float)

    if path.ndim != 2 or path.shape[0] < 2:
        raise ValueError("PStrict至少必须包含起点和终点，且为二维矩阵。")
    if path.shape[1] < 1:
        raise ValueError("PStrict必须至少包含一个关节列。")
    if not np.all(np.isfinite(path)):
        raise ValueError("PStrict不能包含NaN或Inf。")

    number_of_segments = path.shape[0] - 1
    nq = path.shape[1]
    degree = 3
    number_of_control_points = 3 * number_of_segments + 1
    control_points = np.zeros((number_of_control_points, nq), dtype=float)

    # MATLAB: firstControl = 3*(segmentIndex-1)+1 (1-based)
    for segment_index in range(number_of_segments):
        first_control = 3 * segment_index
        control_points[first_control:first_control + 4, :] = np.vstack((
            path[segment_index, :],
            path[segment_index, :],
            path[segment_index + 1, :],
            path[segment_index + 1, :],
        ))

    knots = [0.0] * (degree + 1)
    for knot_index in range(1, number_of_segments):
        knots.extend(
            [float(knot_index) / float(number_of_segments)] * degree
        )
    knots.extend([1.0] * (degree + 1))
    knots = np.asarray(knots, dtype=float)

    expected_knot_count = number_of_control_points + degree + 1
    if knots.size != expected_knot_count:
        raise RuntimeError("安全三次B样条节点数量计算错误。")

    sample_count = _matlab_sample_count(
        number_of_samples, number_of_segments
    )
    parameter = np.linspace(0.0, 1.0, sample_count)
    smooth = np.zeros((sample_count, nq), dtype=float)

    for sample_index in range(sample_count):
        u = float(parameter[sample_index])
        if u >= 1.0:
            segment_index = number_of_segments - 1
            local_parameter = 1.0
        else:
            scaled = u * number_of_segments
            segment_index = int(math.floor(scaled))
            local_parameter = scaled - segment_index

        smooth_step = (
            3.0 * local_parameter ** 2
            - 2.0 * local_parameter ** 3
        )
        smooth[sample_index, :] = (
            path[segment_index, :]
            + smooth_step * (
                path[segment_index + 1, :]
                - path[segment_index, :]
            )
        )

    # 对应 MATLAB 显式覆盖起点、终点。
    smooth[0, :] = path[0, :]
    smooth[-1, :] = path[-1, :]

    # 严格保留 MATLAB splineModel 的字段；不添加其原文件没有的 continuity。
    model = ConfigNode.from_mapping({
        "degree": degree,
        "order": degree + 1,
        "knots": knots,
        "controlPoints": control_points,
        "parameter": parameter,
        "sampledCurve": smooth,
        "source": "piecewise_collinear_cubic_bspline",
    })

    # MATLAB 此处只是复用上游直边证书，并没有重新执行路径碰撞检测。
    validation = ConfigNode.from_mapping({
        "reason": "reused_strict_shortcut_edge_certificates",
        "timedOut": False,
        "elapsedTime": 0.0,
        "checkedEdges": 0,
        "numberOfEdges": number_of_segments,
        "numberOfCheckedStates": 0,
    })

    report = ConfigNode.from_mapping({
        "degree": degree,
        "order": degree + 1,
        "controlPointCount": number_of_control_points,
        "originalSplineSampleCount": smooth.shape[0],
        "outputSampleCount": smooth.shape[0],
        "partitionOfUnityError": 0.0,
        "minimumBasisValue": 0.0,
        "basisValid": True,
        "startError": 0.0,
        "goalError": 0.0,
        "endpointValid": True,
        "jointLimitValid": True,
        "pathValid": True,
        "valid": True,
        "safeCorridorFallback": True,
        "pathClass": "degree_3_piecewise_collinear_bspline",
        "validation": validation,
        "maximumAdjacentJointStep": float(
            np.max(np.abs(np.diff(smooth, axis=0)))
        ),
    })

    return smooth, model, report


# 与 MATLAB 函数名兼容。
RRT_SafeCubicBSpline = rrt_safe_cubic_bspline
