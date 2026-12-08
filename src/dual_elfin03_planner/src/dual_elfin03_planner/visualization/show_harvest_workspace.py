# -*- coding: utf-8 -*-
"""绘制仅用于显示的采摘工作空间长方体。

对应 MATLAB: show_harvest_workspace.m

保持现有 Python 接口 show_harvest_workspace(ax, cfg)，并明确实现 MATLAB
的八顶点、六个面的顺序和 ZYX(Rz*Ry*Rx) 位姿约定。该函数只绘图，
不向 RRT 碰撞环境增加障碍物。
"""
from __future__ import absolute_import, division, print_function

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def _matlab_vector(value, name):
    """对应 MATLAB 的 value(:).'（按列展开）。"""
    try:
        result = np.asarray(value, dtype=float).reshape(-1, order="F")
    except (TypeError, ValueError):
        raise ValueError("{} must be numeric.".format(name))
    if result.size != 3 or not np.all(np.isfinite(result)):
        raise ValueError("{} must contain exactly three finite values.".format(name))
    return result


def _pose_matrix_from_xyz_rpy_zyx(xyz, rpy):
    """对应 trvec2tform(xyz)*eul2tform([yaw,pitch,roll], 'ZYX')。"""
    roll, pitch, yaw = (float(v) for v in rpy)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    rotation = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ], dtype=float)
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation
    transform[:3, 3] = xyz
    return transform


def show_harvest_workspace(ax, cfg):
    """对应 MATLAB show_harvest_workspace(ax,cfg)。

    存在且启用 harvestRegion 时返回 Matplotlib Poly3DCollection 句柄；
    否则返回 None（保留原 Python 的空句柄约定）。
    """
    # 对应 MATLAB 中缺少环境/采摘区域或 enabled=false 时的提前返回。
    if not hasattr(cfg, "environment") or not hasattr(cfg.environment, "harvestRegion"):
        return None
    region = cfg.environment.harvestRegion
    if not hasattr(region, "enabled") or not bool(region.enabled):
        return None

    size_vector = _matlab_vector(region.size, "harvestRegion.size")
    xyz = _matlab_vector(region.xyz, "harvestRegion.xyz")
    rpy = _matlab_vector(region.rpy, "harvestRegion.rpy")
    if np.any(size_vector <= 0.0):
        raise ValueError("harvestRegion.size must contain three positive values.")

    # MATLAB 直接使用 region.color/faceAlpha/edgeAlpha/name，不提供暗中默认值。
    color = _matlab_vector(region.color, "harvestRegion.color")
    face_alpha = float(region.faceAlpha)
    edge_alpha = float(region.edgeAlpha)
    name = str(region.name)

    # MATLAB 顶点顺序：底面 1..4，顶面 5..8。
    half_size = 0.5 * size_vector
    vertices_local = np.array([
        [-1.0, -1.0, -1.0],
        [ 1.0, -1.0, -1.0],
        [ 1.0,  1.0, -1.0],
        [-1.0,  1.0, -1.0],
        [-1.0, -1.0,  1.0],
        [ 1.0, -1.0,  1.0],
        [ 1.0,  1.0,  1.0],
        [-1.0,  1.0,  1.0],
    ], dtype=float) * half_size

    # MATLAB faces 转为 Python 0-based 顶点索引，顺序完全一致。
    faces = np.array([
        [0, 1, 2, 3],
        [4, 7, 6, 5],
        [0, 4, 5, 1],
        [1, 5, 6, 2],
        [2, 6, 7, 3],
        [3, 7, 4, 0],
    ], dtype=int)

    transform = _pose_matrix_from_xyz_rpy_zyx(xyz, rpy)
    homogeneous = np.column_stack((vertices_local, np.ones(8, dtype=float)))
    vertices_world = np.dot(transform, homogeneous.T).T[:, :3]

    # 使用一份 RGBA 面颜色和一份 RGBA 边颜色，以对应 MATLAB 中
    # FaceAlpha 与 EdgeAlpha 独立控制的 patch，而不受全局 alpha 覆盖。
    face_rgba = tuple(color.tolist()) + (face_alpha,)
    edge_rgba = tuple((0.65 * color).tolist()) + (edge_alpha,)
    patch = Poly3DCollection(
        [vertices_world[face] for face in faces],
        facecolors=face_rgba,
        edgecolors=edge_rgba,
        linewidths=1.8,
        label=name,
    )
    ax.add_collection3d(patch)

    ax.text(
        float(xyz[0]), float(xyz[1]), float(xyz[2]),
        "  " + name,
        color=tuple((0.55 * color).tolist()),
        fontweight="bold",
    )
    return patch
