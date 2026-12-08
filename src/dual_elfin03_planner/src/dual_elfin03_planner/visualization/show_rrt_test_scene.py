# -*- coding: utf-8 -*-
"""显示双 Elfin03 的三维 RRT 场景；对应 MATLAB show_RRT_test_scene.m。

保持原 Python 工程的 RobotArtist、draw_environment、工作空间和采摘区域
绘制接口。MATLAB 的规划向量 q 先写入完整 robotReferenceConfiguration，
然后再计算左右 TCP、工作空间中心和法兰到 TCP 的偏置。

注意：cfg.planningToRobotIndices 必须已经转换为 Python 0-based 索引。
RobotArtist 仍接收原版 Python 所用的规划向量 q；它是否能只绘制 URDF
Visual mesh、隐藏 Collision geometry，取决于项目 common.RobotArtist 的实现。
"""
from __future__ import absolute_import, division, print_function

import numpy as np

from .common import (
    RobotArtist,
    draw_environment,
    environment_object_fields,
    format_joint_angle_text,
    require_matplotlib,
    set_axes_equal_limits,
)
from .show_goal_workspace_volume import show_goal_workspace_volume
from .show_harvest_workspace import show_harvest_workspace


# 对应 MATLAB collisionObjectWorldBounds 中 collisionBox 的八个顶点。
_BOX_SIGNS = np.array([
    [-1.0, -1.0, -1.0],
    [ 1.0, -1.0, -1.0],
    [ 1.0,  1.0, -1.0],
    [-1.0,  1.0, -1.0],
    [-1.0, -1.0,  1.0],
    [ 1.0, -1.0,  1.0],
    [ 1.0,  1.0,  1.0],
    [-1.0,  1.0,  1.0],
], dtype=float)


def _matlab_row_vector(value, name):
    """对应 MATLAB value(:).'，按列展开为一维向量。"""
    try:
        vector = np.asarray(value, dtype=float).reshape(-1, order="F")
    except (TypeError, ValueError):
        raise ValueError("{} must be numeric.".format(name))
    return vector


def _full_robot_configuration(cfg, q):
    """MATLAB: qRobot=reference; qRobot(planningIndices)=q。"""
    q_robot = _matlab_row_vector(
        cfg.robotReferenceConfiguration, "cfg.robotReferenceConfiguration"
    ).copy()
    indices = np.asarray(cfg.planningToRobotIndices).reshape(-1, order="F")
    if indices.size != q.size:
        raise ValueError(
            "planningToRobotIndices has {} entries but q has {} joints.".format(
                indices.size, q.size
            )
        )
    if indices.size and (
        not np.all(np.isfinite(indices.astype(float)))
        or not np.all(indices == indices.astype(int))
    ):
        raise ValueError("planningToRobotIndices must contain integer indices.")
    indices = indices.astype(int)
    if np.any(indices < 0) or np.any(indices >= q_robot.size):
        raise ValueError(
            "planningToRobotIndices must be Python 0-based indices "
            "inside robotReferenceConfiguration."
        )
    if np.unique(indices).size != indices.size:
        raise ValueError("planningToRobotIndices contains duplicate indices.")
    q_robot[indices] = q
    return q_robot


def _world_position(robot, q_robot, frame_name):
    """对应 MATLAB getTransform(...,bodyName) 后 tform2trvec。"""
    placement = robot.world_frame_placement(q_robot, str(frame_name))
    return np.asarray(placement.translation, dtype=float).reshape(3)


def _collision_object_world_bounds(item, metadata):
    """对应 MATLAB collisionObjectWorldBounds，使用 Python 障碍物表示。

    box / forbidden_box 是 MATLAB collisionBox 的 Python 对应类型；
    其他类型沿用 MATLAB 的非盒体分支，仅用位姿中心计算边界。
    """
    object_type, _, size_vector, transform = environment_object_fields(
        item, metadata
    )
    transform = np.asarray(transform, dtype=float).reshape(4, 4)
    center = transform[:3, 3].copy()
    if str(object_type).lower() not in ("box", "forbidden_box"):
        return center, center.copy()

    half_size = 0.5 * np.asarray(size_vector, dtype=float).reshape(3)
    vertices_local = _BOX_SIGNS * half_size
    vertices_world = (
        np.dot(transform[:3, :3], vertices_local.T).T + center
    )
    return (
        np.min(vertices_world, axis=0),
        np.max(vertices_world, axis=0),
    )


def _display_limits(cfg, obstacle, q_robot):
    """对应 MATLAB：左右工作空间球体 + TCP 偏置 + 环境盒，外加 5 cm。"""
    robot = cfg.robot
    manufacturer = cfg.manufacturer

    centers = np.vstack([
        _world_position(robot, q_robot, manufacturer.leftWorkspaceCenterBody),
        _world_position(robot, q_robot, manufacturer.rightWorkspaceCenterBody),
    ])
    # 对刚性法兰到 TCP 变换，世界位置差的模长等于相对平移模长。
    left_offset = np.linalg.norm(
        _world_position(robot, q_robot, cfg.leftEEName)
        - _world_position(robot, q_robot, cfg.leftFlangeName)
    )
    right_offset = np.linalg.norm(
        _world_position(robot, q_robot, cfg.rightEEName)
        - _world_position(robot, q_robot, cfg.rightFlangeName)
    )
    radius = (
        float(manufacturer.maximumReach)
        + max(float(left_offset), float(right_offset))
        + 0.08
    )
    minimum = np.min(centers, axis=0) - radius
    maximum = np.max(centers, axis=0) + radius

    raw_metadata = getattr(getattr(obstacle, "fixed", None), "metadata", None)
    metadata = [] if raw_metadata is None else list(raw_metadata)
    raw_environment = getattr(obstacle, "env", None)
    environment = [] if raw_environment is None else list(raw_environment)
    for index, item in enumerate(environment):
        meta = metadata[index] if index < len(metadata) else None
        object_minimum, object_maximum = _collision_object_world_bounds(
            item, meta
        )
        minimum = np.minimum(minimum, object_minimum)
        maximum = np.maximum(maximum, object_maximum)

    display_margin = 0.05
    return np.column_stack((
        minimum - display_margin,
        maximum + display_margin,
    ))


def _apply_matlab_like_axes(ax, limits):
    """保持 MATLAB xlim/ylim/zlim 的独立值，并尽量实现 axis equal。"""
    limits = np.asarray(limits, dtype=float).reshape(3, 2)
    ax.set_xlim(float(limits[0, 0]), float(limits[0, 1]))
    ax.set_ylim(float(limits[1, 0]), float(limits[1, 1]))
    ax.set_zlim(float(limits[2, 0]), float(limits[2, 1]))
    extent = np.maximum(limits[:, 1] - limits[:, 0], np.finfo(float).eps)
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect(tuple(float(value) for value in extent))
    else:
        # 旧 Matplotlib 的近似方案；可能适当扩大轴范围。
        set_axes_equal_limits(ax, limits)


def show_rrt_test_scene(cfg=None, obstacle=None, q=None, show=True):
    """对应 MATLAB show_RRT_test_scene(cfg,obstacle,q)，返回 Figure。"""
    # 1. 默认输入。现项目为双 Elfin03，不再使用 RM75 配置。
    if cfg is None:
        from ..dual_arm_efin3_config import dual_arm_efin3_config
        cfg = dual_arm_efin3_config(load_robot_model=True)
    if obstacle is None:
        from ..obstacle_create import obstacle_create
        obstacle = obstacle_create(cfg)
    if q is None:
        q = cfg.qHome

    q = _matlab_row_vector(q, "q")
    if q.size != int(cfg.nq):
        raise ValueError(
            "q must contain {} joint angles; got {}.".format(cfg.nq, q.size)
        )
    q_robot = _full_robot_configuration(cfg, q)

    # 2. Figure / Axes。
    plt, _ = require_matplotlib()
    figure = plt.figure(figsize=(10.0, 8.0), facecolor="white")
    try:
        figure.canvas.manager.set_window_title(
            "Elfin03双臂可旋转RRT测试环境"
        )
    except (AttributeError, NotImplementedError):
        pass
    ax = figure.add_subplot(111, projection="3d")
    figure.subplots_adjust(left=0.07, right=0.85, bottom=0.12, top=0.94)

    # 3. 机器人 URDF Visual mesh。保留原 Python RobotArtist 的规划向量
    # 输入合同；这个辅助类需要在内部使用 cfg 的关节映射显示完整模型。
    robot_artist = RobotArtist(
        ax, cfg, q, show_frames=True, prefer_meshes=True
    )

    # 4. 实际规划环境的盒体与名称；禁入区域的颜色由 common.draw_environment
    # 实现（主程序原本亦如此）。
    draw_environment(ax, obstacle, show_names=True)

    # 5. 左右工作空间、采摘区域和 TCP 标记。
    show_goal_workspace_volume(ax, cfg, obstacle)
    show_harvest_workspace(ax, cfg)
    left_tcp_position = _world_position(cfg.robot, q_robot, cfg.leftEEName)
    right_tcp_position = _world_position(cfg.robot, q_robot, cfg.rightEEName)

    ax.scatter(
        [left_tcp_position[0]],
        [left_tcp_position[1]],
        [left_tcp_position[2]],
        s=80,
        facecolors="none",
        edgecolors="red",
        linewidths=2.0,
        label="左臂TCP",
        depthshade=False,
    )
    ax.scatter(
        [right_tcp_position[0]],
        [right_tcp_position[1]],
        [right_tcp_position[2]],
        s=80,
        facecolors="none",
        edgecolors="blue",
        linewidths=2.0,
        label="右臂TCP",
        depthshade=False,
    )

    # 6. 轴范围：必须使用当前 qRobot，不应重新使用 qHome 代替。
    limits = _display_limits(cfg, obstacle, q_robot)
    _apply_matlab_like_axes(ax, limits)
    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")
    ax.set_zlabel("Z / m")
    ax.grid(True)
    ax.view_init(elev=25.0, azim=135.0)
    try:
        ax.set_proj_type("ortho")
    except (AttributeError, NotImplementedError):
        pass
    ax.set_title(
        "Elfin03双臂 + RRT测试场景  |  "
        "左TCP: ({:.3f}, {:.3f}, {:.3f}) m  "
        "右TCP: ({:.3f}, {:.3f}, {:.3f}) m".format(
            left_tcp_position[0], left_tcp_position[1], left_tcp_position[2],
            right_tcp_position[0], right_tcp_position[1], right_tcp_position[2],
        )
    )

    # 7. 底部显示当前规划关节角（双 Elfin03 为 12 个）。
    figure.text(
        0.5, 0.035, format_joint_angle_text(q),
        ha="center", va="center", fontsize=11, fontweight="bold",
        family="monospace", color=(0.10, 0.10, 0.10),
        bbox=dict(
            facecolor=(0.95, 0.95, 0.95),
            edgecolor=(0.70, 0.70, 0.70),
            boxstyle="square,pad=0.45",
            linewidth=1.0,
        ),
    )
    figure._rrt_robot_artist = robot_artist
    figure._rrt_axes = ax
    # 方便对照 MATLAB qRobot 以及排查完整 URDF 的关节映射。
    figure._rrt_q_robot = q_robot.copy()
    figure.canvas.draw_idle()
    if show:
        plt.show(block=False)
    return figure


# MATLAB 名称兼容别名。
show_RRT_test_scene = show_rrt_test_scene
