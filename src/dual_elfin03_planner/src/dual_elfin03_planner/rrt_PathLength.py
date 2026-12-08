#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np


def RRT_PathLength(P, weight):

    # RRT_PATHLENGTH Weighted geometric length of a joint-space polyline.

    if np.asarray(P).size == 0:
        lengthValue = 0
        return lengthValue

    P = np.asarray(P, dtype=float)
    weight = np.asarray(weight, dtype=float).reshape(-1, order="F")

    # MATLAB的单行路径在NumPy中也按二维矩阵处理。
    if P.ndim == 1:
        P = P.reshape(1, -1)

    if P.shape[1] != weight.size or np.any(~np.isfinite(P)):

        raise ValueError("P或weight无效。")

    difference = np.diff(P, n=1, axis=0)

    lengthValue = np.sum(
        np.lib.scimath.sqrt(
            np.sum(
                difference ** 2 * weight.reshape(1, -1),
                axis=1
            )
        )
    )

    return lengthValue.item()
