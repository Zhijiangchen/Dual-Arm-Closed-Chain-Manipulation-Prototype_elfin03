#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
单关节状态有效性检查。

对应 MATLAB：
    RRT_StateValid.m

默认行为与 MATLAB 版本保持一致：
    1. 关节向量维数检查；
    2. NaN / Inf 检查；
    3. 安全规划关节限位检查；
    4. 调用 collision_backend_check；
    5. 复制碰撞结果；
    6. 分类统一 reason；
    7. 返回 is_valid, detail。

说明：
    - detail.invalidJointIndex 按 MATLAB 语义使用 1-based 编号。
    - backend_callback 是 Python 测试/替换后端兼容入口；
      不传入时，行为对应 MATLAB 的 collision_backend_check(q,obstacle)。
"""

from __future__ import absolute_import, division, print_function

import numpy as np

from .config_node import ConfigNode


def _empty_detail():
    """对应 MATLAB 函数开头的 detail 初始化。"""
    detail = ConfigNode()

    detail.reason = ""
    detail.q = np.zeros(0, dtype=float)
    detail.invalidJointIndex = np.zeros(0, dtype=int)

    detail.dimensionMismatch = False
    detail.nonFiniteConfiguration = False
    detail.jointLimitViolation = False

    detail.selfCollision = False
    detail.environmentCollision = False
    detail.safetyDistanceViolation = False

    detail.minimumSelfDistance = float("inf")
    detail.minimumEnvironmentDistance = float("inf")

    detail.backendResult = None
    detail.exceptionMessage = ""
    detail.exceptionIdentifier = ""

    # 对应 MATLAB 新增诊断字段。
    detail.collidingEnvironmentPairs = []
    detail.allowedBaseContactPairsRemoved = []
    detail.environmentCollisionMask = np.zeros(
        (0, 0),
        dtype=bool,
    )

    return detail


def _backend_has_field(backend_result, name):
    """对应 MATLAB isfield(backendResult,name)。"""
    if isinstance(backend_result, dict):
        return name in backend_result
    return hasattr(backend_result, name)


def _backend_get_required(backend_result, name):
    """
    获取 MATLAB 中直接访问的必需字段。

    MATLAB 对：
        backendResult.success
        backendResult.selfCollision
        ...
    是直接字段访问，字段不存在会报错。
    Python 这里也不静默补默认值。
    """
    if isinstance(backend_result, dict):
        if name not in backend_result:
            raise AttributeError(
                "collision backend result is missing required field '{}'.".format(
                    name
                )
            )
        return backend_result[name]

    if not hasattr(backend_result, name):
        raise AttributeError(
            "collision backend result is missing required field '{}'.".format(
                name
            )
        )

    return getattr(backend_result, name)


def _backend_get_optional(backend_result, name, default):
    """对应 MATLAB isfield(...) 后的可选诊断字段读取。"""
    if isinstance(backend_result, dict):
        return backend_result.get(name, default)
    return getattr(backend_result, name, default)


def _as_matlab_row_vector(value):
    """
    对应 MATLAB：
        q = q(:).';

    MATLAB 的 (:) 使用列优先顺序，因此显式使用 order='F'。
    """
    return np.asarray(
        value,
        dtype=float,
    ).reshape(-1, order="F")


def rrt_state_valid(
    q,
    obstacle,
    backend_callback=None,
):
    """
    检查单个关节状态。

    参数
    ----
    q : array-like
        当前规划关节配置。
    obstacle : ConfigNode / object
        RRT 障碍物及碰撞配置。
    backend_callback : callable or None
        Python 测试兼容入口。
        None 时对应 MATLAB：
            collision_backend_check(q, obstacle)

    返回
    ----
    is_valid : bool
    detail : ConfigNode
    """

    is_valid = False
    detail = _empty_detail()

    # ============================================================
    # MATLAB:
    #     q = q(:).';
    #     detail.q = q;
    # ============================================================
    q = _as_matlab_row_vector(q)
    detail.q = q.copy()

    # ============================================================
    # 1. 维度检查
    # ============================================================
    if q.size != int(obstacle.nq):
        detail.reason = "configuration_dimension_mismatch"
        detail.dimensionMismatch = True
        return is_valid, detail

    # ============================================================
    # 2. NaN / Inf 检查
    # ============================================================
    if np.any(~np.isfinite(q)):
        detail.reason = "configuration_contains_nan_or_inf"
        detail.nonFiniteConfiguration = True
        return is_valid, detail

    # ============================================================
    # 3. 关节限位检查
    # ============================================================
    tolerance = 1.0e-10

    q_min = _as_matlab_row_vector(
        obstacle.qMin
    )
    q_max = _as_matlab_row_vector(
        obstacle.qMax
    )

    below_minimum = (
        q < q_min - tolerance
    )
    above_maximum = (
        q > q_max + tolerance
    )
    invalid_mask = np.logical_or(
        below_minimum,
        above_maximum,
    )

    if np.any(invalid_mask):
        # MATLAB:
        #     detail.invalidJointIndex = find(invalidMask);
        #
        # find() 返回 1-based 编号。
        invalid_indices = (
            np.flatnonzero(invalid_mask).astype(int) + 1
        )

        detail.reason = "joint_limit_violation"
        detail.jointLimitViolation = True
        detail.invalidJointIndex = invalid_indices

        # MATLAB 中这两个字段只在发生限位违规时创建。
        detail.lowerViolation = below_minimum.copy()
        detail.upperViolation = above_maximum.copy()

        return is_valid, detail

    # ============================================================
    # 4. 碰撞后端检查
    # ============================================================
    if backend_callback is None:
        from .collision_backend_check import (
            collision_backend_check,
        )
        backend_callback = collision_backend_check

    try:
        # 默认与 MATLAB 完全对应：
        # backendResult = collision_backend_check(q,obstacle);
        backend_result = backend_callback(
            q.copy(),
            obstacle,
        )

    except TypeError:
        # 仅作为 Python 单元测试兼容入口。
        # 正式运行默认 backend 不会走这里。
        try:
            backend_result = backend_callback(
                q.copy()
            )
        except Exception as exc:
            detail.reason = "collision_backend_exception"
            detail.exceptionMessage = str(exc)
            detail.exceptionIdentifier = (
                "{}.{}".format(
                    exc.__class__.__module__,
                    exc.__class__.__name__,
                )
            )
            return is_valid, detail

    except Exception as exc:
        detail.reason = "collision_backend_exception"
        detail.exceptionMessage = str(exc)
        detail.exceptionIdentifier = (
            "{}.{}".format(
                exc.__class__.__module__,
                exc.__class__.__name__,
            )
        )
        return is_valid, detail

    detail.backendResult = backend_result
    detail.allowedEnvironmentContactPairsRemoved = _backend_get_optional(
        backend_result, 'allowedEnvironmentContactPairsRemoved', [])

    # ============================================================
    # 透传 backend 可选诊断字段
    # ============================================================
    if _backend_has_field(
        backend_result,
        "collidingEnvironmentPairs",
    ):
        detail.collidingEnvironmentPairs = (
            _backend_get_optional(
                backend_result,
                "collidingEnvironmentPairs",
                [],
            )
        )

    if _backend_has_field(
        backend_result,
        "allowedBaseContactPairsRemoved",
    ):
        detail.allowedBaseContactPairsRemoved = (
            _backend_get_optional(
                backend_result,
                "allowedBaseContactPairsRemoved",
                [],
            )
        )

    if _backend_has_field(
        backend_result,
        "environmentCollisionMask",
    ):
        detail.environmentCollisionMask = np.asarray(
            _backend_get_optional(
                backend_result,
                "environmentCollisionMask",
                np.zeros((0, 0), dtype=bool),
            ),
            dtype=bool,
        )

    # ============================================================
    # MATLAB:
    #     if ~backendResult.success
    # ============================================================
    try:
        backend_success = bool(
            _backend_get_required(
                backend_result,
                "success",
            )
        )
    except Exception as exc:
        detail.reason = "collision_backend_exception"
        detail.exceptionMessage = str(exc)
        detail.exceptionIdentifier = (
            "{}.{}".format(
                exc.__class__.__module__,
                exc.__class__.__name__,
            )
        )
        return is_valid, detail

    if not backend_success:
        detail.reason = "collision_backend_failed"

        # MATLAB 直接读取 exceptionMessage。
        try:
            detail.exceptionMessage = str(
                _backend_get_required(
                    backend_result,
                    "exceptionMessage",
                )
            )
        except Exception:
            detail.exceptionMessage = ""

        # exceptionIdentifier 在 MATLAB 中是可选字段。
        if _backend_has_field(
            backend_result,
            "exceptionIdentifier",
        ):
            detail.exceptionIdentifier = str(
                _backend_get_optional(
                    backend_result,
                    "exceptionIdentifier",
                    "",
                )
            )

        return is_valid, detail

    # ============================================================
    # 5. 复制碰撞结果
    # ============================================================
    try:
        detail.selfCollision = bool(
            _backend_get_required(
                backend_result,
                "selfCollision",
            )
        )

        detail.environmentCollision = bool(
            _backend_get_required(
                backend_result,
                "environmentCollision",
            )
        )

        detail.safetyDistanceViolation = bool(
            _backend_get_required(
                backend_result,
                "safetyDistanceViolation",
            )
        )

        detail.minimumSelfDistance = float(
            _backend_get_required(
                backend_result,
                "minimumSelfDistance",
            )
        )

        detail.minimumEnvironmentDistance = float(
            _backend_get_required(
                backend_result,
                "minimumEnvironmentDistance",
            )
        )

    except Exception as exc:
        # MATLAB 在字段缺失时会直接异常。
        # Python 版本将其归一化为后端异常，避免程序直接崩溃，
        # 但不会像旧 Python 那样静默填 False/Inf。
        detail.reason = "collision_backend_exception"
        detail.exceptionMessage = str(exc)
        detail.exceptionIdentifier = (
            "{}.{}".format(
                exc.__class__.__module__,
                exc.__class__.__name__,
            )
        )
        return is_valid, detail

    # ============================================================
    # 6. 分类失败原因
    # ============================================================
    if detail.selfCollision:
        detail.reason = "self_collision"
        return is_valid, detail

    if detail.environmentCollision:
        detail.reason = "environment_collision"
        return is_valid, detail

    if detail.safetyDistanceViolation:
        detail.reason = "safety_distance_violation"
        return is_valid, detail

    # ============================================================
    # 7. 有效状态
    # ============================================================
    is_valid = True
    detail.reason = "valid"

    return is_valid, detail


# MATLAB 名称兼容别名。
RRT_StateValid = rrt_state_valid
