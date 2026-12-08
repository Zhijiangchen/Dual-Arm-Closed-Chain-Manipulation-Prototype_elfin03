#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""双 TCP 入口；复用 MATLAB plan_world_target_rrt 的完整规划主链。"""
from __future__ import absolute_import, division, print_function

import numpy as np

from .config_node import ConfigNode
from .elfin03_fk import dual_elfin03_fk
from .plan_world_target_rrt import plan_world_target_rrt


def plan_dual_world_targets(
        cfg, obstacle, q_start, left_target, right_target, options=None):
    """把左右目标组成 MATLAB 4x4x2 输入并进入统一规划流程。"""
    if options is None:
        options = ConfigNode()
    elif isinstance(options, dict):
        options = ConfigNode.from_mapping(options)
    else:
        options = options.copy()
    # 兼容已有双臂 Action 字段，统一映射到 MATLAB 总入口命名。
    if hasattr(options, "maxTotalTime") and not hasattr(options, "maxComputationTime"):
        options.maxComputationTime = options.maxTotalTime
    if hasattr(options, "desiredTime") and not hasattr(options, "desiredTrajectoryTime"):
        options.desiredTrajectoryTime = options.desiredTime
    dual_target = np.stack((
        np.asarray(left_target, dtype=float).reshape(4, 4),
        np.asarray(right_target, dtype=float).reshape(4, 4),
    ), axis=2)
    result = plan_world_target_rrt(
        cfg, obstacle, q_start, dual_target, options)

    # 保留既有双臂 action server 字段，同时不另建简化规划分支。
    result.planningReport = result.trajectoryReport
    if bool(result.success):
        result.goalFK = dual_elfin03_fk(cfg, result.qGoal)
    return result
