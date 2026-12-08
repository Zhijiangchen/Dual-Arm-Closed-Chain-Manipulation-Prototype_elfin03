# -*- coding: utf-8 -*-
"""RRT 均匀采样与目标偏置，对应 MATLAB RRT_sample.m。

对于合法的有限输入，算法与 MATLAB 相同：
先抽取一个随机数决定是否返回 q_bias；
否则在每个关节的规划范围内独立均匀采样。

MATLAB 与 NumPy 的随机种子初始化方式不保证相同的随机序列。
本版本额外拒绝非有限值和空关节向量，避免无效状态进入碰撞检测。
"""

from __future__ import absolute_import, division, print_function

import numpy as np


def _random_scalar(random_generator):
    """获取一个 [0, 1) 随机数。"""

    if random_generator is None:
        value = np.random.random()

    elif hasattr(random_generator, "random_sample"):
        value = random_generator.random_sample()

    elif hasattr(random_generator, "random"):
        value = random_generator.random()

    elif hasattr(random_generator, "rand"):
        value = random_generator.rand()

    else:
        raise TypeError(
            "Unsupported random-generator interface."
        )

    value = float(value)

    if not np.isfinite(value) or not 0.0 <= value < 1.0:
        raise ValueError(
            "Random generator must produce values in [0, 1)."
        )

    return value


def _random_vector(random_generator, count):
    """获取 count 个相互独立的 [0, 1) 随机数。"""

    if random_generator is None:

        values = np.random.random(count)

    elif hasattr(random_generator, "random_sample"):

        values = random_generator.random_sample(count)

    elif hasattr(random_generator, "random"):

        try:
            values = random_generator.random(count)

        except TypeError:
            # 兼容 Python random.Random
            values = [
                random_generator.random()
                for _ in range(count)
            ]

    elif hasattr(random_generator, "rand"):

        values = random_generator.rand(count)

    elif hasattr(random_generator, "uniform"):

        try:
            values = random_generator.uniform(
                0.0,
                1.0,
                size=count
            )

        except TypeError:
            values = [
                random_generator.uniform(0.0, 1.0)
                for _ in range(count)
            ]

    else:
        raise TypeError(
            "Unsupported random-generator interface."
        )

    values = np.asarray(
        values,
        dtype=float
    ).reshape(-1)

    if (
        values.size != count
        or not np.all(np.isfinite(values))
        or np.any(values < 0.0)
        or np.any(values >= 1.0)
    ):
        raise ValueError(
            "Random generator must produce {} values "
            "in [0, 1).".format(count)
        )

    return values


def _uniform_vector(random_generator, lower, upper):
    """对应 MATLAB 的 qMin + rand(size(qMin)).*(qMax-qMin)。"""

    return (
        lower
        + _random_vector(
            random_generator,
            lower.size
        ) * (upper - lower)
    )


def _as_column_major_vector(value, name):
    """对应 MATLAB 的 value(:).'，按列展开为一维关节向量。"""

    try:
        result = np.asarray(
            value,
            dtype=float
        ).reshape(-1, order="F")

    except (TypeError, ValueError):
        raise ValueError(
            "{} must be numeric.".format(name)
        )

    if result.size == 0 or not np.all(np.isfinite(result)):
        raise ValueError(
            "{} must be nonempty and finite.".format(name)
        )

    return result


def rrt_sample(
    iteration,
    q_min,
    q_max,
    q_bias,
    goal_bias,
    random_generator=None
):
    """
    对应 MATLAB：

        qRand = RRT_sample(
            iteration,
            qMin,
            qMax,
            qBias,
            goalBias
        )

    返回：
        q_rand：长度为 nq 的 NumPy 一维关节向量。
    """

    # ========================================================
    # 1. 检查 iteration
    # ========================================================

    try:
        iteration_value = np.asarray(
            iteration,
            dtype=float
        )

    except (TypeError, ValueError):
        raise ValueError(
            "iteration must be a positive integer."
        )

    # MATLAB 接受 1.0、2.0 等数值整数。
    if (
        iteration_value.ndim != 0
        or not np.isfinite(iteration_value)
        or iteration_value < 1
        or np.fix(iteration_value) != iteration_value
    ):
        raise ValueError(
            "iteration must be a positive integer."
        )

    # ========================================================
    # 2. 规范化关节向量
    # ========================================================

    q_min = _as_column_major_vector(
        q_min,
        "q_min"
    )

    q_max = _as_column_major_vector(
        q_max,
        "q_max"
    )

    q_bias = _as_column_major_vector(
        q_bias,
        "q_bias"
    )

    # ========================================================
    # 3. 检查维度及规划范围
    # ========================================================

    if (
        q_min.size != q_max.size
        or q_bias.size != q_min.size
        or np.any(q_min >= q_max)
    ):
        raise ValueError(
            "q_min, q_max or q_bias is invalid."
        )

    # ========================================================
    # 4. 检查目标偏置概率
    # ========================================================

    try:
        bias_value = np.asarray(
            goal_bias,
            dtype=float
        )

    except (TypeError, ValueError):
        raise ValueError(
            "goal_bias must lie in [0,1]."
        )

    if (
        bias_value.ndim != 0
        or not np.isfinite(bias_value)
        or bias_value < 0.0
        or bias_value > 1.0
    ):
        raise ValueError(
            "goal_bias must lie in [0,1]."
        )

    # ========================================================
    # 5. 检查偏置目标是否位于规划范围内
    # ========================================================

    if (
        np.any(q_bias < q_min)
        or np.any(q_bias > q_max)
    ):
        raise ValueError(
            "q_bias lies outside the planning limits."
        )

    # ========================================================
    # 6. 对应 MATLAB：if rand < goalBias
    # ========================================================

    if _random_scalar(
        random_generator
    ) < float(bias_value):

        return q_bias.copy()

    # ========================================================
    # 7. 对应 MATLAB：均匀采样
    # ========================================================

    return _uniform_vector(
        random_generator,
        q_min,
        q_max
    )


def make_random_state(random_seed):
    """创建局部随机数生成器，使 Python 运行可复现。"""

    return np.random.RandomState(
        int(random_seed)
    )


# MATLAB 名称兼容入口
RRT_sample = rrt_sample