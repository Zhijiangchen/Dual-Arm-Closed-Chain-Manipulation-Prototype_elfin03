#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import numpy as np

from dual_elfin03_planner.elfin03_fk import rm75_fk
from dual_elfin03_planner.visualization import show_RRT_test_scene


def _actual_tcp_paths(cfg, q_path):
    left = np.zeros((q_path.shape[0], 3)); right = np.zeros_like(left)
    for index, configuration in enumerate(q_path):
        fk = rm75_fk(cfg, configuration)
        left[index] = fk.leftPositionWorld; right[index] = fk.rightPositionWorld
    return left, right


def show_pregrasp_grasp_result(cfg, obstacle, result, show=False):
    # SHOW_PREGRASP_GRASP_RESULT 复用规划阶段场景并叠加期望/实际TCP轨迹。
    if not bool(result.success):
        raise ValueError("result must be a successful pregrasp-to-grasp plan.")
    figure = show_RRT_test_scene(cfg, obstacle, result.qGrasp, show=False)
    ax = figure._rrt_axes
    left_actual, right_actual = _actual_tcp_paths(cfg, np.asarray(result.q))
    left_desired = np.asarray(result.desiredLeftTransforms[:3, 3, :]).T
    right_desired = np.asarray(result.desiredRightTransforms[:3, 3, :]).T
    ax.plot(left_desired[:, 0], left_desired[:, 1], left_desired[:, 2], "--",
            color=(.2, .2, .2), linewidth=1.5, label="left desired local +Z")
    ax.plot(left_actual[:, 0], left_actual[:, 1], left_actual[:, 2], "-",
            color=(.1, .75, .2), linewidth=2.5, label="left actual TCP")
    ax.plot(right_desired[:, 0], right_desired[:, 1], right_desired[:, 2], "--",
            color=(.45, .2, .65), linewidth=1.5, label="right desired local +Z")
    ax.plot(right_actual[:, 0], right_actual[:, 1], right_actual[:, 2], "-",
            color=(.85, .2, .9), linewidth=2.5, label="right actual TCP")
    alignment = int(result.alignmentEndPythonIndex)
    for path in (left_actual, right_actual):
        ax.scatter(*path[0], s=90, c=[(.1, .8, .2)], edgecolors="k")
        ax.scatter(*path[alignment], s=80, c=[(1., .65, .05)], marker="d", edgecolors="k")
        ax.scatter(*path[-1], s=100, c=[(.95, .1, .1)], edgecolors="k")
    for transform in (result.approachReport.TWorldLeftStart,
                      result.approachReport.TWorldRightStart):
        origin = transform[:3, 3]; local_x = transform[:3, 0]; length = .055
        ax.quiver(origin[0], origin[1], origin[2], *(length*local_x),
                  color=(.85, .05, .05), linewidth=2.0)
    view = np.asarray(result.options.visualizationViewAngle, dtype=float)
    ax.view_init(elev=float(view[1]), azim=float(view[0]))
    ax.set_title("Elfin03 dual-arm PreGrasp to Grasp: joint_6 alignment + local +Z {:.1f} cm".format(
        100.0*float(result.options.approachDistance)))
    ax.legend(loc="best")
    figure.canvas.draw_idle()
    if show:
        import matplotlib.pyplot as plt
        plt.show(block=False)
    return figure


def show_control_reference(time_values, q, dq, ddq, alignment_end_index, show=False):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(3, 1, figsize=(10.8, 8.2), sharex=True)
    data = (np.rad2deg(q), np.rad2deg(dq), np.rad2deg(ddq))
    labels = ("q / deg", "dq / (deg/s)", "ddq / (deg/s^2)")
    marker_time = float(time_values[int(alignment_end_index)])
    for index, ax in enumerate(axes):
        ax.plot(time_values, data[index], linewidth=1.0)
        ax.axvline(marker_time, linestyle="--", color="k", label="joint_6 alignment end")
        ax.grid(True); ax.set_ylabel(labels[index])
    axes[0].set_title("12-joint fixed-period control reference")
    axes[-1].set_xlabel("time / s")
    figure.tight_layout()
    if show:
        plt.show(block=False)
    return figure


showPregraspGraspResult = show_pregrasp_grasp_result
