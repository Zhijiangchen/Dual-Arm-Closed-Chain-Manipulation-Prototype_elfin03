#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np


def RRT_Distance(q1, q2, weight):

    # RRT_DISTANCE Weighted Euclidean distance in joint space.

    q1 = np.asarray(q1).reshape(-1, order="F")
    q2 = np.asarray(q2).reshape(-1, order="F")
    weight = np.asarray(weight).reshape(-1, order="F")

    if q1.size != q2.size or weight.size != q1.size:

        raise ValueError("q1、q2和weight维数必须相同。")

    if (not np.all(np.isfinite(np.concatenate((q1, q2, weight))))
            or np.any(weight <= 0)):

        raise ValueError("输入必须有限，且weight必须严格为正。")

    difference = q2 - q1

    distance = np.sqrt(np.sum(weight * difference ** 2))

    return distance.item()


rrt_distance = RRT_Distance
