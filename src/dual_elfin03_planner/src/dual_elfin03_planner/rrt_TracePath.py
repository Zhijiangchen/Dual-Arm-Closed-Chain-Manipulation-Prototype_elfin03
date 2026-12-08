#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np


def RRT_TracePath(G, nodeIndex):
    # RRT_TRACEPATH Return vertices ordered from root to nodeIndex.

    # Python树索引统一从0开始；MATLAB的根节点parent=0在Python中对应-1。
    # 因此有效nodeIndex包含0，结束哨兵为-1，必须与树创建/扩展代码一致。
    vertices = G["V"] if isinstance(G, dict) else G.V
    parents = G["parent"] if isinstance(G, dict) else G.parent
    vertices = np.asarray(vertices)
    parents = np.asarray(parents).reshape(-1, order="F")

    indices = []
    while nodeIndex != -1:
        if nodeIndex < 0 or nodeIndex >= vertices.shape[0]:
            raise ValueError("树的parent索引无效。")
        indices.append(nodeIndex)  # %#ok<AGROW>
        nodeIndex = parents[nodeIndex]

    path = vertices[np.asarray(indices[::-1], dtype=int), :]
    return path