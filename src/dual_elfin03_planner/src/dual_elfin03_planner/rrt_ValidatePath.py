#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import print_function

import timeit
import numpy as np

from .rrt_ObstacleFree import RRT_ObstacleFree
from .rrt_StateValid import RRT_StateValid


class _Report(dict):
    """MATLAB struct-style field access, also usable as a Python dict."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value


def _obstacle_field(obstacle, name):
    if isinstance(obstacle, dict):
        return obstacle[name]
    return getattr(obstacle, name)


def _detail_field(detail, name, default=None):
    if isinstance(detail, dict):
        return detail.get(name, default)
    return getattr(detail, name, default)


def RRT_ValidatePath(P, obstacle, maxTime=float('inf')):
    # RRT_VALIDATEPATH 验证完整路径，支持可选时间预算。

    if maxTime is None:
        maxTime = float('inf')

    # 对应 MATLAB validateattributes(maxTime,{'numeric'},
    #     {'scalar','real','positive'},mfilename,"maxTime");
    maxTimeArray = np.asarray(maxTime)
    if (maxTimeArray.size != 1 or
            maxTimeArray.dtype.kind not in 'iuf' or
            np.iscomplexobj(maxTimeArray)):
        raise ValueError('maxTime必须是正实数标量。')
    maxTime = float(maxTimeArray.reshape(-1)[0])
    if np.isnan(maxTime) or maxTime <= 0:
        raise ValueError('maxTime必须是正实数标量。')

    validationTimer = timeit.default_timer()

    # MATLAB P 是 N×nq 路径矩阵。对 Python 一维输入按单个节点处理。
    P = np.asarray(P, dtype=float)
    if P.ndim == 1:
        P = P.reshape(1, -1) if P.size else P.reshape(0, 0)
    elif P.ndim != 2:
        raise ValueError('P必须是二维路径矩阵。')

    isValid = False
    report = _Report()
    report.reason = ''
    report.numberOfNodes = P.shape[0]
    report.numberOfEdges = max(0, P.shape[0] - 1)
    report.checkedEdges = 0
    report.numberOfCheckedStates = 0
    report.failedEdgeIndex = float('nan')
    report.edgeDetail = None
    report.firstStateDetail = None
    report.timedOut = False
    report.elapsedTime = 0.0

    if P.size == 0:
        report.reason = 'empty_path'
        return isValid, report

    if P.shape[1] != _obstacle_field(obstacle, 'nq'):
        report.reason = 'path_dimension_mismatch'
        return isValid, report

    if np.any(~np.isfinite(P)):
        report.reason = 'path_contains_nan_or_inf'
        return isValid, report

    # 先检查首点。随后每条边只检查alpha>0的状态；上一条边的终点就是
    # 下一条边已知有效的起点。
    firstValid, firstDetail = RRT_StateValid(P[0, :], obstacle)
    report.numberOfCheckedStates = 1
    report.firstStateDetail = firstDetail

    if not firstValid:
        report.reason = 'invalid_first_path_state'
        report.edgeDetail = firstDetail
        report.elapsedTime = timeit.default_timer() - validationTimer
        return isValid, report

    if P.shape[0] == 1:
        isValid = True
        report.reason = 'valid_single_node_path'
        report.elapsedTime = timeit.default_timer() - validationTimer
        return isValid, report

    for k in range(P.shape[0] - 1):
        remainingTime = maxTime - (timeit.default_timer() - validationTimer)

        if remainingTime <= 0:
            report.reason = 'path_validation_time_budget_exceeded'
            report.timedOut = True
            report.elapsedTime = timeit.default_timer() - validationTimer
            return isValid, report

        edgeValid, edgeDetail = RRT_ObstacleFree(
            P[k, :], P[k + 1, :], obstacle, True, remainingTime)

        # MATLAB 循环 k=1,2,...；Python 循环 k=0,1,...。
        report.checkedEdges = k + 1
        report.numberOfCheckedStates = (
            report.numberOfCheckedStates +
            _detail_field(edgeDetail, 'numberOfCheckedStates'))

        if not edgeValid:
            if _detail_field(edgeDetail, 'timedOut', False):
                report.reason = 'path_validation_time_budget_exceeded'
                report.timedOut = True
            else:
                report.reason = 'invalid_path_edge'

            report.failedEdgeIndex = k + 1
            report.edgeDetail = edgeDetail
            report.elapsedTime = timeit.default_timer() - validationTimer
            return isValid, report

    isValid = True
    report.reason = 'valid'
    report.elapsedTime = timeit.default_timer() - validationTimer

    return isValid, report
