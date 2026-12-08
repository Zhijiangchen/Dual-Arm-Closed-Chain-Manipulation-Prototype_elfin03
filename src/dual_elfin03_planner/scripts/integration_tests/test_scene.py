#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐项对应 MATLAB test_scene.m 的双 Elfin03 场景/目标可行性入口。"""
from __future__ import absolute_import, division, print_function

import os
import numpy as np
import rospy

from dual_elfin03_planner import (
    check_goal_workspace,
    dual_elfin03_ik,
    dual_arm_efin3_config,
    obstacle_create,
    pose_matrix_from_xyz_rpy,
    validate_world_frame_contract,
)
from dual_elfin03_planner.visualization import show_rrt_test_scene
from dual_elfin03_planner.visualization.common import (
    configure_matplotlib_backend,
    safe_3d_legend,
)


def _vector_param(name, default):
    value = np.asarray(rospy.get_param(name, default), dtype=float).reshape(-1)
    if value.size != 3 or not np.all(np.isfinite(value)):
        raise ValueError("{} must contain three finite values.".format(name))
    return value


def _optional_path_param(name):
    value = str(rospy.get_param(name, "")).strip()
    return value if value else None


def _expand_axis_to_point(ax, point, margin):
    point = np.asarray(point, dtype=float).reshape(3)
    xlim, ylim, zlim = ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()
    ax.set_xlim3d(min(xlim[0], point[0] - margin), max(xlim[1], point[0] + margin))
    ax.set_ylim3d(min(ylim[0], point[1] - margin), max(ylim[1], point[1] + margin))
    ax.set_zlim3d(min(zlim[0], point[2] - margin), max(zlim[1], point[2] + margin))


def _draw_arm_goal(ax, name, target, arm_report, dual_ik_success):
    target_position = target[:3, 3]
    if bool(arm_report.accepted) and bool(dual_ik_success):
        color = np.asarray([0.10, 0.80, 0.20])
        label = "terminal IK exists (path connectivity not checked)"
    elif bool(arm_report.accepted):
        color = np.asarray([1.00, 0.55, 0.05])
        label = "envelope passed, collision-free joint IK not found"
    else:
        color = np.asarray([0.95, 0.10, 0.10])
        label = "REJECTED: {}".format(arm_report.reason)

    ax.scatter(
        [target_position[0]], [target_position[1]], [target_position[2]],
        s=150, c=[tuple(color)], edgecolors="black", linewidths=1.5,
        label="{} {}".format(name, label),
    )
    flange_position = np.asarray(arm_report.TWorldFlangeGoal, dtype=float)[:3, 3]
    ax.scatter(
        [flange_position[0]], [flange_position[1]], [flange_position[2]],
        s=75, c=[(1.00, 0.80, 0.05)], marker="D",
        edgecolors=(0.25, 0.20, 0.00),
    )
    ax.plot(
        [flange_position[0], target_position[0]],
        [flange_position[1], target_position[1]],
        [flange_position[2], target_position[2]],
        "--", color=(0.25, 0.25, 0.25), linewidth=1.2,
    )
    ax.text(
        flange_position[0], flange_position[1], flange_position[2],
        "  {} flange/P".format(name), color=(0.35, 0.28, 0.00),
        fontweight="bold",
    )
    ax.text(
        target_position[0], target_position[1], target_position[2],
        "  {} {}".format(name, label), color=tuple(0.70 * color),
        fontweight="bold", fontsize=11,
    )
    orientation_colors = [
        (1.00, 0.15, 0.15), (0.10, 0.70, 0.15), (0.10, 0.30, 1.00)]
    for axis_index in range(3):
        direction = 0.10 * target[:3, axis_index]
        ax.quiver(
            target_position[0], target_position[1], target_position[2],
            direction[0], direction[1], direction[2],
            color=orientation_colors[axis_index], linewidth=2.0,
            arrow_length_ratio=0.20,
        )
    _expand_axis_to_point(ax, target_position, 0.12)


def _print_arm(name, report):
    print("\n{} arm geometric classification:".format(name))
    print("  Accepted: {}".format(int(bool(report.accepted))))
    print("  Reason: {}".format(report.reason))
    print("  Workspace centre ({}): {} m".format(
        report.workspaceCenterBody,
        np.array2string(np.asarray(report.workspaceCenterWorld), precision=6)))
    print("  J1/cylinder axis ({}): {}".format(
        report.workspaceAxisBody,
        np.array2string(np.asarray(report.workspaceAxisWorld), precision=6)))
    print("  Flange spherical radius: {:.6f} / {:.6f} m".format(
        float(report.sphericalRadius), float(report.outerRadius)))
    print("  Flange cylindrical radius: {:.6f} / {:.6f} m".format(
        float(report.cylindricalRadius), float(report.innerCylinderRadius)))
    if str(report.toolObstacleName):
        print("  Obstacle: {}".format(report.toolObstacleName))


def main():
    rospy.init_node("test_scene", anonymous=False)
    show_window = bool(rospy.get_param("~show_window", True))
    block_window = bool(rospy.get_param("~block_window", True))
    figure_file = str(rospy.get_param("~figure_file", "")).strip()
    backend = configure_matplotlib_backend(show_window=show_window)
    if show_window and not bool(backend.get("interactive_available", False)):
        show_window, block_window = False, False
        if not figure_file:
            figure_file = os.path.expanduser("~/rrt_connect_outputs/test_scene.png")

    cfg = dual_arm_efin3_config(
        mounting_mode=str(rospy.get_param("~mounting_mode", "table")),
        base_xyz_world=_vector_param("~base_xyz_world", [0.0, 0.0, 0.0]),
        base_rpy_world=np.deg2rad(_vector_param("~base_rpy_deg", [0.0, 0.0, 0.0])),
        yaml_path=_optional_path_param("~config_file"),
        urdf_path=_optional_path_param("~urdf_file"),
        load_robot_model=True,
    )
    obstacle = obstacle_create(cfg)
    q_init = np.asarray(cfg.qPlanningStart, dtype=float).reshape(-1)

    left_xyz = _vector_param("~left_target_xyz_world", [-0.125, 0.0, 0.065])
    left_rpy = np.deg2rad(_vector_param("~left_target_rpy_deg", [0.0, 90.0, 0.0]))
    right_xyz = _vector_param("~right_target_xyz_world", [0.125, 0.0, 0.065])
    right_rpy = np.deg2rad(_vector_param("~right_target_rpy_deg", [0.0, -90.0, 0.0]))
    left_goal = pose_matrix_from_xyz_rpy(left_xyz, left_rpy)
    right_goal = pose_matrix_from_xyz_rpy(right_xyz, right_rpy)
    dual_goal = np.stack((left_goal, right_goal), axis=2)

    workspace_report = check_goal_workspace(cfg, obstacle, dual_goal)
    ik_report = None
    if bool(workspace_report.accepted):
        ik_options = cfg.ik.copy()
        ik_options.initialGuess = q_init.copy()
        ik_options.obstacle = obstacle
        ik_options.maxSolveTime = float(cfg.planning.ikTime)
        _, ik_report = dual_elfin03_ik(cfg, dual_goal, ik_options)

    figure = show_rrt_test_scene(cfg, obstacle, q_init, show=False)
    figure._rrt_axes.set_title("Dual-Elfin3 target-pose feasibility")
    _draw_arm_goal(
        figure._rrt_axes, "LEFT", left_goal, workspace_report.left,
        ik_report is not None and ik_report.success)
    _draw_arm_goal(
        figure._rrt_axes, "RIGHT", right_goal, workspace_report.right,
        ik_report is not None and ik_report.success)
    safe_3d_legend(figure._rrt_axes, loc="best")
    figure.canvas.draw_idle()

    print("\n========== Dual-arm target pre-check ==========")
    print("Left TCP world XYZ:  {} m".format(np.array2string(left_xyz, precision=6)))
    print("Left TCP world RPY:  {} deg".format(np.array2string(np.rad2deg(left_rpy), precision=6)))
    print("Right TCP world XYZ: {} m".format(np.array2string(right_xyz, precision=6)))
    print("Right TCP world RPY: {} deg".format(np.array2string(np.rad2deg(right_rpy), precision=6)))
    print("Accepted: {}".format(int(bool(workspace_report.accepted))))
    print("Reason: {}".format(workspace_report.reason))
    _print_arm("LEFT", workspace_report.left)
    _print_arm("RIGHT", workspace_report.right)
    if ik_report is not None:
        print("Exact collision-free IK: {}".format(int(bool(ik_report.success))))
        print("IK reason: {}".format(ik_report.reason))
        print("IK attempts: {}".format(int(ik_report.attemptedPairs)))
        print("Collision-free distinct IK count: {}".format(
            int(ik_report.uniqueCollisionFreeCount)))
    print("==============================================")

    frame_report = validate_world_frame_contract(cfg, obstacle, q_init)
    print(frame_report)
    print("world, base_link and both TCP transforms are consistent.")

    if figure_file:
        figure_file = os.path.abspath(os.path.expanduser(figure_file))
        directory = os.path.dirname(figure_file)
        if directory and not os.path.isdir(directory):
            os.makedirs(directory)
        figure.savefig(figure_file, dpi=160, bbox_inches="tight")
        print("Figure saved: {}".format(figure_file))
    if show_window:
        import matplotlib.pyplot as plt
        plt.show(block=block_window)


if __name__ == "__main__":
    main()
