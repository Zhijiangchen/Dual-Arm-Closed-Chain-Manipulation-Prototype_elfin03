#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np


def RRT_Nearest(G, qTarget, weight):

    # RRT_NEAREST Return the nearest tree vertex under the weighted metric.

    qTarget = np.asarray(qTarget, dtype=float).reshape(-1, order="F")
    weight = np.asarray(weight, dtype=float).reshape(-1, order="F")

    # 兼容 MATLAB struct 风格（G.V）及 Python dict 风格（G["V"]）。
    vertices = G.get("V", None) if isinstance(G, dict) else getattr(G, "V", None)

    if vertices is None:
        raise ValueError("G.V为空或维数错误。")

    vertices = np.asarray(vertices, dtype=float)

    # MATLAB 的 1×D 行向量在 Python 中也可表示为一维数组。
    if vertices.ndim == 1:
        vertices = vertices.reshape(1, -1)

    if (vertices.ndim != 2 or vertices.size == 0
            or vertices.shape[1] != qTarget.size):

        raise ValueError("G.V为空或维数错误。")

    if weight.size != vertices.shape[1] or np.any(weight <= 0):

        raise ValueError("weight维数错误或包含非正值。")

    difference = vertices - qTarget

    distanceSquared = np.sum(weight * difference ** 2, axis=1)

    nearestIndex = int(np.argmin(distanceSquared))

    return nearestIndex
