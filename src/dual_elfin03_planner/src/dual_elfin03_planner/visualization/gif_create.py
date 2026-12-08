# -*- coding: utf-8 -*-
"""对应 MATLAB `gif_create.m`。

使用 Matplotlib + PillowWriter 保存循环 GIF。机器人优先绘制 URDF visual mesh，
无法加载 mesh 时退化为关节骨架。所有环境、工作空间和 TCP 轨迹都在 world
坐标系中绘制。
"""
from __future__ import absolute_import, division, print_function

from datetime import datetime
import os

import numpy as np

from ..config_node import ConfigNode
from .common import (
    RobotArtist,
    calculate_environment_plot_limits,
    calculate_full_scene_plot_limits,
    calculate_path_plot_limits,
    calculate_tcp_positions,
    calculate_workspace_plot_limits,
    densify_joint_path,
    draw_environment,
    format_joint_angle_text,
    require_matplotlib,
    safe_3d_legend,
    set_axes_equal_limits,
    validate_plot_limits,
)
from .show_goal_workspace_volume import show_goal_workspace_volume
from .show_harvest_workspace import show_harvest_workspace


class _LegacyPillowWriter(object):
    """Small Pillow writer for Matplotlib versions before PillowWriter."""

    def __init__(self, fps):
        from PIL import Image

        self._image_class = Image
        self._fps = float(fps)
        self._figure = None
        self._filename = None
        self._frames = []

    class _SavingContext(object):
        def __init__(self, writer, figure, filename, dpi):
            self.writer = writer
            self.figure = figure
            self.filename = filename
            self.dpi = dpi

        def __enter__(self):
            self.writer._figure = self.figure
            self.writer._filename = self.filename
            self.writer._frames = []
            if self.dpi is not None:
                self.figure.set_dpi(float(self.dpi))
            return self.writer

        def __exit__(self, exception_type, exception, traceback):
            if exception_type is None:
                self.writer._save()
            return False

    def saving(self, figure, filename, dpi=None):
        return self._SavingContext(self, figure, filename, dpi)

    def grab_frame(self):
        self._figure.canvas.draw()
        width, height = self._figure.canvas.get_width_height()
        frame = self._image_class.frombytes(
            "RGB",
            (int(width), int(height)),
            self._figure.canvas.tostring_rgb(),
        )
        self._frames.append(frame)

    def _save(self):
        if not self._frames:
            raise RuntimeError("Cannot save an empty GIF animation.")
        duration_ms = max(1, int(round(1000.0 / self._fps)))
        self._frames[0].save(
            self._filename,
            format="GIF",
            save_all=True,
            append_images=self._frames[1:],
            duration=duration_ms,
            loop=0,
        )


def _create_pillow_writer(frame_rate):
    """Use Matplotlib's writer when available, otherwise the PIL backend."""
    try:
        from matplotlib.animation import PillowWriter

        return PillowWriter(fps=frame_rate, metadata={"loop": 0})
    except ImportError:
        # Ubuntu 18.04's Matplotlib predates the public PillowWriter class,
        # while python-pil still provides reliable animated-GIF output.
        return _LegacyPillowWriter(frame_rate)


def _as_options(options):
    if options is None:
        options = ConfigNode()
    elif isinstance(options, dict):
        options = ConfigNode.from_mapping(options)
    elif hasattr(options, "copy"):
        options = options.copy()
    else:
        raise TypeError("options must be dict, ConfigNode or None.")

    defaults = {
        "frameRate": 20.0,
        "maxAnimationJointStep": np.deg2rad(2.0),
        "viewAngle": [135.0, 25.0],
        "plotLimits": None,
        "figurePosition": [120, 70, 1050, 800],
        "livePause": True,
        "showEnvironment": True,
        "showWorkspaceEnvelope": True,
        "showHarvestWorkspace": True,
        # MATLAB-like global scene view is the default.  Use viewMode="path"
        # only when a deliberately local close-up is desired.
        "viewMode": "global",
        "globalSceneMarginRatio": 0.10,
        "showWindow": True,
        "dpi": 100,
        "rawLeftTCP": None,
        "rawRightTCP": None,
        "rawLeftLabel": "RRT原始TCP轨迹",
        "finalLeftLabel": "最终TCP轨迹",
        "startLabel": "起点TCP",
        "goalLabel": "目标TCP",
        "currentLeftLabel": "当前TCP",
        "executedLeftLabel": "已执行TCP轨迹",
        "rawRightLabel": "右臂RRT原始TCP轨迹",
        "finalRightLabel": "右臂最终TCP轨迹",
        "currentRightLabel": "右臂当前TCP",
        "executedRightLabel": "右臂已执行TCP轨迹",
        "animationTitleFormat": "Elfin03双臂无碰撞路径动态回放  {} / {}",
        "finalTitle": "Elfin03双臂到达目标点：GIF保存完成",
        "gifFile": "RRT_Connect_Animation_{}.gif".format(datetime.now().strftime("%Y%m%d_%H%M%S")),
    }
    for name, value in defaults.items():
        if not hasattr(options, name) or getattr(options, name) is None:
            setattr(options, name, value)

    options.frameRate = float(options.frameRate)
    options.maxAnimationJointStep = float(options.maxAnimationJointStep)
    options.viewAngle = np.asarray(options.viewAngle, dtype=float).reshape(-1)
    if not np.isfinite(options.frameRate) or options.frameRate <= 0.0:
        raise ValueError("options.frameRate must be finite and positive.")
    if not np.isfinite(options.maxAnimationJointStep) or options.maxAnimationJointStep <= 0.0:
        raise ValueError("options.maxAnimationJointStep must be finite and positive.")
    if options.viewAngle.size != 2 or not np.all(np.isfinite(options.viewAngle)):
        raise ValueError("options.viewAngle must be [azimuth,elevation].")
    for name in ("livePause", "showEnvironment", "showWorkspaceEnvelope", "showHarvestWorkspace", "showWindow"):
        if not isinstance(getattr(options, name), (bool, np.bool_)):
            raise ValueError("options.{} must be bool.".format(name))
    options.viewMode = str(getattr(options, "viewMode", "global")).strip().lower()
    if options.viewMode in ("global_scene", "scene", "full", "full_scene", "matlab"):
        options.viewMode = "global"
    if options.viewMode not in ("global", "workspace", "environment", "path"):
        raise ValueError("options.viewMode must be global, workspace, environment or path.")
    options.globalSceneMarginRatio = float(getattr(options, "globalSceneMarginRatio", 0.10))
    if not np.isfinite(options.globalSceneMarginRatio) or options.globalSceneMarginRatio < 0.0:
        raise ValueError("options.globalSceneMarginRatio must be finite and non-negative.")
    options.gifFile = os.path.abspath(os.path.expanduser(str(options.gifFile)))
    if options.plotLimits is not None:
        options.plotLimits = validate_plot_limits(options.plotLimits)
    return options


def _validate_tcp_path(value, name):
    path = np.asarray(value, dtype=float)
    if path.ndim != 2 or path.shape[0] < 1 or path.shape[1] != 3:
        raise ValueError("{} must be a non-empty N x 3 matrix.".format(name))
    if not np.all(np.isfinite(path)):
        raise ValueError("{} must contain finite values.".format(name))
    return path


def gif_create(cfg, obstacle, p_raw, p_short, options=None):
    options = _as_options(options)
    p_short = np.asarray(p_short, dtype=float)
    if p_short.ndim != 2 or p_short.shape[0] < 1:
        raise ValueError("PShort is empty or not a two-dimensional path.")
    if p_short.shape[1] != int(cfg.nq):
        raise ValueError("PShort must have {} columns.".format(cfg.nq))
    if p_raw is None or np.asarray(p_raw).size == 0:
        p_raw = p_short
    p_raw = np.asarray(p_raw, dtype=float)
    if p_raw.ndim != 2 or p_raw.shape[1] != int(cfg.nq):
        raise ValueError("PRaw must have shape N x cfg.nq.")

    animation_path = densify_joint_path(p_short, options.maxAnimationJointStep)
    raw_tcp = calculate_tcp_positions(cfg, p_raw, cfg.leftEEName)
    short_tcp = calculate_tcp_positions(cfg, p_short, cfg.leftEEName)
    animation_tcp = calculate_tcp_positions(cfg, animation_path, cfg.leftEEName)
    raw_right_tcp = calculate_tcp_positions(cfg, p_raw, cfg.rightEEName)
    short_right_tcp = calculate_tcp_positions(cfg, p_short, cfg.rightEEName)
    animation_right_tcp = calculate_tcp_positions(
        cfg, animation_path, cfg.rightEEName)
    # 非RRT阶段可直接传入笛卡尔期望轨迹，与 MATLAB 的覆盖规则一致。
    if options.rawLeftTCP is not None:
        raw_tcp = _validate_tcp_path(options.rawLeftTCP, "options.rawLeftTCP")
    if options.rawRightTCP is not None:
        raw_right_tcp = _validate_tcp_path(options.rawRightTCP, "options.rawRightTCP")
    all_tcp = np.vstack((
        raw_tcp, short_tcp, animation_tcp,
        raw_right_tcp, short_right_tcp, animation_right_tcp,
    ))

    if options.plotLimits is not None:
        plot_limits = options.plotLimits
    elif options.viewMode == "global":
        plot_limits = calculate_full_scene_plot_limits(
            cfg,
            obstacle,
            tcp_positions=all_tcp,
            joint_path=np.vstack((p_raw, p_short, animation_path)),
            include_workspace=bool(options.showWorkspaceEnvelope),
            include_environment=bool(options.showEnvironment),
            include_harvest_workspace=bool(options.showHarvestWorkspace),
            margin_ratio=float(options.globalSceneMarginRatio),
        )
    elif options.viewMode == "workspace":
        plot_limits = calculate_workspace_plot_limits(cfg, all_tcp)
    elif options.viewMode == "environment":
        plot_limits = calculate_environment_plot_limits(obstacle, all_tcp)
    else:
        plot_limits = calculate_path_plot_limits(all_tcp)
    plot_limits = validate_plot_limits(plot_limits)

    output_folder = os.path.dirname(options.gifFile)
    if output_folder and not os.path.isdir(output_folder):
        os.makedirs(output_folder)
    if os.path.isfile(options.gifFile):
        os.remove(options.gifFile)

    plt, _ = require_matplotlib()

    figure = plt.figure(figsize=(10.5, 8.0), facecolor="white")
    ax = figure.add_subplot(111, projection="3d")
    figure.subplots_adjust(left=0.06, right=0.83, bottom=0.13, top=0.94)
    robot_artist = RobotArtist(ax, cfg, animation_path[0], show_frames=False, prefer_meshes=True)

    if options.showEnvironment:
        draw_environment(ax, obstacle, show_names=True)
    if options.showWorkspaceEnvelope:
        show_goal_workspace_volume(ax, cfg, obstacle)
    if options.showHarvestWorkspace:
        show_harvest_workspace(ax, cfg)

    ax.plot(raw_tcp[:, 0], raw_tcp[:, 1], raw_tcp[:, 2], "--", color=(0.20, 0.20, 0.20), linewidth=1.5, label=options.rawLeftLabel)
    ax.plot(short_tcp[:, 0], short_tcp[:, 1], short_tcp[:, 2], "-", color=(0.10, 0.80, 0.20), linewidth=2.5, label=options.finalLeftLabel)
    ax.scatter([short_tcp[0, 0]], [short_tcp[0, 1]], [short_tcp[0, 2]], s=90, color=(0.10, 0.80, 0.20), edgecolors="black", label=options.startLabel)
    ax.scatter([short_tcp[-1, 0]], [short_tcp[-1, 1]], [short_tcp[-1, 2]], s=90, color=(0.95, 0.10, 0.10), edgecolors="black", label=options.goalLabel)
    current_marker = ax.scatter([animation_tcp[0, 0]], [animation_tcp[0, 1]], [animation_tcp[0, 2]], s=100, color=(0.10, 0.40, 1.00), edgecolors="black", label=options.currentLeftLabel)
    executed_line, = ax.plot([], [], [], color=(0.10, 0.40, 1.00), linewidth=2.0, label=options.executedLeftLabel)
    ax.plot(raw_right_tcp[:, 0], raw_right_tcp[:, 1], raw_right_tcp[:, 2], "--", color=(0.45, 0.20, 0.65), linewidth=1.5, label=options.rawRightLabel)
    ax.plot(short_right_tcp[:, 0], short_right_tcp[:, 1], short_right_tcp[:, 2], "-", color=(0.75, 0.20, 0.90), linewidth=2.5, label=options.finalRightLabel)
    current_right_marker = ax.scatter(
        [animation_right_tcp[0, 0]], [animation_right_tcp[0, 1]],
        [animation_right_tcp[0, 2]], s=100, color=(0.85, 0.20, 0.95),
        edgecolors="black", label=options.currentRightLabel)
    executed_right_line, = ax.plot(
        [], [], [], color=(0.85, 0.20, 0.95), linewidth=2.0,
        label=options.executedRightLabel)

    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")
    ax.set_zlabel("Z / m")
    ax.grid(True)
    set_axes_equal_limits(ax, plot_limits)
    ax.view_init(elev=float(options.viewAngle[1]), azim=float(options.viewAngle[0]))
    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass
    safe_3d_legend(ax, loc="best")
    joint_text = figure.text(
        0.5, 0.035, format_joint_angle_text(animation_path[0]),
        ha="center", va="center", fontsize=10, fontweight="bold", family="monospace",
        bbox=dict(facecolor=(0.95, 0.95, 0.95), edgecolor=(0.70, 0.70, 0.70), boxstyle="round,pad=0.35"),
    )

    writer = _create_pillow_writer(options.frameRate)
    executed = []
    executed_right = []
    print("Creating GIF with {} frames: {}".format(animation_path.shape[0], options.gifFile))
    with writer.saving(figure, options.gifFile, dpi=float(options.dpi)):
        for index in range(animation_path.shape[0]):
            robot_artist.update(animation_path[index])
            executed.append(animation_tcp[index].copy())
            executed_right.append(animation_right_tcp[index].copy())
            executed_array = np.asarray(executed)
            executed_right_array = np.asarray(executed_right)
            executed_line.set_data(executed_array[:, 0], executed_array[:, 1])
            executed_line.set_3d_properties(executed_array[:, 2])
            current_marker._offsets3d = (
                [animation_tcp[index, 0]],
                [animation_tcp[index, 1]],
                [animation_tcp[index, 2]],
            )
            executed_right_line.set_data(
                executed_right_array[:, 0], executed_right_array[:, 1])
            executed_right_line.set_3d_properties(executed_right_array[:, 2])
            current_right_marker._offsets3d = (
                [animation_right_tcp[index, 0]],
                [animation_right_tcp[index, 1]],
                [animation_right_tcp[index, 2]],
            )
            joint_text.set_text(format_joint_angle_text(animation_path[index]))
            ax.set_title(options.animationTitleFormat.format(
                index + 1, animation_path.shape[0]))
            figure.canvas.draw()
            writer.grab_frame()
            if options.livePause and options.showWindow:
                plt.pause(1.0 / options.frameRate)

    ax.set_title(options.finalTitle)
    figure.canvas.draw_idle()
    print("GIF saved: {}".format(options.gifFile))
    if options.showWindow:
        plt.show(block=False)
    return options.gifFile, figure
