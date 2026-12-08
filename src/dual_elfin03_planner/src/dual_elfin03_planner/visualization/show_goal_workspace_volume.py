# -*- coding: utf-8 -*-
"""Visualize the two flange workspaces; MATLAB show_goal_workspace_volume.m.

Two Elfin03 arms are handled through cfg.manufacturer.* body names and
workspace dimensions. No RM75 dimensions or six-/twelve-axis assumptions
are hard-coded here.

Default return value matches MATLAB's cloudHandle: a two-element list of
Matplotlib scatter handles, ordered [left, right]. For the former Python
list-of-dictionaries output, pass return_details=True.

The input configuration must already use Python's zero-based
cfg.planningToRobotIndices. The MATLAB 1-based indices must be converted
when the Python configuration is constructed; this function deliberately
does not guess the index base.
"""
from __future__ import absolute_import, division, print_function

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .common import make_poly3d_legend_safe, placement_to_matrix


def _points_inside_environment(points_world, obstacle, inflation):
    """MATLAB pointsInsideEnvironment, for the Python box representation.

    MATLAB's collisionBox.X/Y/Z correspond to the *planning* box size
    in obstacle_create; the Python equivalent is env_item.planningSize.
    """
    points_world = np.asarray(points_world, dtype=float).reshape(-1, 3)
    inside = np.zeros(points_world.shape[0], dtype=bool)

    # MATLAB returns immediately when checkEnvironment or env is absent.
    if (
        not hasattr(obstacle, "checkEnvironment")
        or not bool(obstacle.checkEnvironment)
        or not hasattr(obstacle, "env")
    ):
        return inside

    homogeneous = np.column_stack(
        (points_world, np.ones(points_world.shape[0], dtype=float))
    ).T

    for environment_object in obstacle.env:
        # MATLAB uses isa(object, "collisionBox").  The Python obstacle
        # contains box metadata; "forbidden_box" is also a collisionBox.
        object_type = getattr(environment_object, "type", "box")
        if str(object_type) not in ("box", "forbidden_box"):
            continue

        pose = np.asarray(
            environment_object.TWorldObject, dtype=float
        ).reshape(4, 4)
        planning_size = np.asarray(
            environment_object.planningSize, dtype=float
        ).reshape(3)
        half_size = 0.5 * planning_size + float(inflation)

        # MATLAB: pointsObject = (object.Pose \\ homogeneous).'
        local = np.linalg.solve(pose, homogeneous).T[:, :3]
        inside |= np.all(np.abs(local) <= half_size, axis=1)

    return inside


def _rgba_tuple(rgb, alpha):
    color = np.asarray(rgb, dtype=float).reshape(-1)
    if color.size == 3:
        return tuple(color.tolist() + [float(alpha)])
    if color.size == 4:
        return tuple(color[:3].tolist() + [float(alpha)])
    raise ValueError("color must contain 3 or 4 values")


def _safe_plot_surface(
    ax, x, y, z, face_rgb, face_alpha,
    edge_rgb, line_width, edge_alpha=None, label=None,
):
    """Use explicit RGBA colors to avoid older Matplotlib 3-D issues."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    if x.shape != y.shape or x.shape != z.shape:
        return None
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        return None
    if not (
        np.all(np.isfinite(x))
        and np.all(np.isfinite(y))
        and np.all(np.isfinite(z))
    ):
        return None

    facecolors = np.empty(x.shape + (4,), dtype=float)
    facecolors[...] = _rgba_tuple(face_rgb, face_alpha)
    if edge_alpha is not None:
        edge_color = _rgba_tuple(edge_rgb, edge_alpha)
    else:
        edge_color = edge_rgb

    surface = ax.plot_surface(
        x, y, z,
        rstride=1, cstride=1,
        facecolors=facecolors,
        edgecolor=edge_color,
        linewidth=float(line_width),
        shade=False,
        antialiased=True,
    )
    surface.set_label(str(label) if label else "_nolegend_")
    make_poly3d_legend_safe(surface)
    return surface


def _safe_scatter3(ax, points, size, rgb, alpha, edge_alpha=0.02):
    """Return an artist even for zero points, like MATLAB scatter3."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    points = points[np.all(np.isfinite(points), axis=1), :]
    scatter = ax.scatter(
        points[:, 0], points[:, 1], points[:, 2],
        s=float(size),
        facecolors=[_rgba_tuple(rgb, alpha)],
        edgecolors=[_rgba_tuple(rgb, edge_alpha)],
        linewidths=0.2,
        depthshade=False,
    )
    scatter.set_label("_nolegend_")
    return scatter


def _full_home_configuration(cfg):
    """MATLAB: qRobot = reference; qRobot(mapping) = qHome."""
    q_home = np.asarray(
        cfg.qHome, dtype=float
    ).reshape(-1, order="F")
    if not hasattr(cfg, "robotReferenceConfiguration"):
        return q_home.copy()
    q_robot = np.asarray(
        cfg.robotReferenceConfiguration, dtype=float
    ).reshape(-1, order="F").copy()

    raw_indices = np.asarray(cfg.planningToRobotIndices)
    if raw_indices.size != q_home.size:
        raise ValueError(
            "planningToRobotIndices must contain one index per qHome joint."
        )
    try:
        numeric_indices = np.asarray(raw_indices, dtype=float).reshape(-1, order="F")
    except (TypeError, ValueError):
        raise ValueError("planningToRobotIndices must be integer indices.")
    if not np.all(np.isfinite(numeric_indices)) or np.any(
        numeric_indices != np.floor(numeric_indices)
    ):
        raise ValueError("planningToRobotIndices must be integer indices.")
    indices = numeric_indices.astype(int)
    if (
        np.any(indices < 0)
        or np.any(indices >= q_robot.size)
        or np.unique(indices).size != indices.size
    ):
        raise ValueError(
            "planningToRobotIndices must be unique zero-based indices "
            "in robotReferenceConfiguration (convert MATLAB indices upstream)."
        )
    q_robot[indices] = q_home
    return q_robot


def _draw_one_arm_workspace(
    ax, cfg, obstacle, center_body, axis_body, arm_name, arm_color,
    q_robot=None,
):
    """MATLAB drawOneArmWorkspace: a sphere less inner cylinder and boxes."""
    if q_robot is None:
        q_robot = _full_home_configuration(cfg)

    center_placement = cfg.robot.world_frame_placement(
        q_robot, str(center_body)
    )
    axis_placement = cfg.robot.world_frame_placement(
        q_robot, str(axis_body)
    )
    center_world = np.asarray(
        center_placement.translation, dtype=float
    ).reshape(3)
    rotation_world_workspace = placement_to_matrix(
        axis_placement
    )[:3, :3]

    outer_radius = float(cfg.manufacturer.maximumReach)
    inner_radius = float(
        cfg.manufacturer.workspaceInnerCylinderRadius
    )
    if (
        not np.isfinite(outer_radius)
        or not np.isfinite(inner_radius)
        or outer_radius <= 0.0
        or inner_radius < 0.0
        or inner_radius > outer_radius
    ):
        raise ValueError("Invalid manufacturer workspace radii.")

    # MATLAB: ndgrid(linspace(max(.02,innerRadius),outerRadius,15),
    #                linspace(0,pi,20),linspace(-pi,pi,40)).
    radial = np.linspace(max(0.02, inner_radius), outer_radius, 15)
    polar = np.linspace(0.0, np.pi, 20)
    azimuth = np.linspace(-np.pi, np.pi, 40)
    radius_grid, polar_grid, azimuth_grid = np.meshgrid(
        radial, polar, azimuth, indexing="ij"
    )
    x = radius_grid * np.sin(polar_grid) * np.cos(azimuth_grid)
    y = radius_grid * np.sin(polar_grid) * np.sin(azimuth_grid)
    z = radius_grid * np.cos(polar_grid)
    # (: ) in MATLAB enumerates ndgrid entries in column-major order.
    points_workspace = np.column_stack(
        (x.ravel(order="F"), y.ravel(order="F"), z.ravel(order="F"))
    )
    keep = (
        np.linalg.norm(points_workspace[:, :2], axis=1) >= inner_radius
    )
    points_workspace = points_workspace[keep, :]
    points_world = (
        np.dot(rotation_world_workspace, points_workspace.T).T
        + center_world
    )
    points_world = points_world[
        ~_points_inside_environment(
            points_world, obstacle, cfg.toolCollision.radius
        ),
        :,
    ]

    # MATLAB sphere(64): a 65 x 65 gridded surface.
    longitude, latitude = np.meshgrid(
        np.linspace(-np.pi, np.pi, 65),
        np.linspace(-np.pi / 2.0, np.pi / 2.0, 65),
        indexing="xy",
    )
    sphere_local = outer_radius * np.column_stack(
        (
            (np.cos(latitude) * np.cos(longitude)).ravel(),
            (np.cos(latitude) * np.sin(longitude)).ravel(),
            np.sin(latitude).ravel(),
        )
    )
    sphere_world = (
        np.dot(rotation_world_workspace, sphere_local.T).T
        + center_world
    )
    sphere_shape = longitude.shape
    outer_shell = _safe_plot_surface(
        ax,
        sphere_world[:, 0].reshape(sphere_shape),
        sphere_world[:, 1].reshape(sphere_shape),
        sphere_world[:, 2].reshape(sphere_shape),
        face_rgb=arm_color,
        face_alpha=0.060,
        edge_rgb=0.80 * np.asarray(arm_color, dtype=float),
        edge_alpha=0.07,
        line_width=0.15,
    )

    cloud = _safe_scatter3(
        ax, points_world, size=7, rgb=arm_color,
        alpha=0.045, edge_alpha=0.02,
    )

    # MATLAB cylinder(innerRadius,64): 2 x 65 samples, plus two caps.
    cylinder_half_height = np.sqrt(
        max(0.0, outer_radius ** 2 - inner_radius ** 2)
    )
    theta_grid, height_grid = np.meshgrid(
        np.linspace(0.0, 2.0 * np.pi, 65),
        np.asarray((-cylinder_half_height, cylinder_half_height)),
        indexing="xy",
    )
    cylinder_local = np.column_stack(
        (
            (inner_radius * np.cos(theta_grid)).ravel(),
            (inner_radius * np.sin(theta_grid)).ravel(),
            height_grid.ravel(),
        )
    )
    cylinder_world = (
        np.dot(rotation_world_workspace, cylinder_local.T).T
        + center_world
    )
    cylinder_shape = theta_grid.shape
    cylinder_surface = _safe_plot_surface(
        ax,
        cylinder_world[:, 0].reshape(cylinder_shape),
        cylinder_world[:, 1].reshape(cylinder_shape),
        cylinder_world[:, 2].reshape(cylinder_shape),
        face_rgb=(1.00, 0.78, 0.05),
        face_alpha=0.32,
        edge_rgb=(0.85, 0.55, 0.00),
        edge_alpha=0.28,
        line_width=0.4,
    )
    cylinder_3d = cylinder_world.reshape((2, 65, 3))
    caps = Poly3DCollection(
        [cylinder_3d[0, :, :], cylinder_3d[1, ::-1, :]],
        facecolors=[_rgba_tuple((1.00, 0.78, 0.05), 0.22)] * 2,
        edgecolors="none",
    )
    caps.set_label("_nolegend_")
    ax.add_collection3d(caps)

    center_marker = ax.scatter(
        [center_world[0]], [center_world[1]], [center_world[2]],
        s=45, color=[arm_color], edgecolors="black", depthshade=False,
    )
    center_marker.set_label("_nolegend_")
    center_text = ax.text(
        center_world[0], center_world[1], center_world[2],
        "  {}工作空间中心".format(arm_name),
        color=tuple(0.65 * np.asarray(arm_color, dtype=float)),
        fontweight="bold",
    )
    center_text.set_label("_nolegend_")

    # Best-effort equivalent of MATLAB uistack(...,"bottom").
    # mpl_toolkits.mplot3d uses its own depth sorting, so rendering is
    # geometrically equivalent but cannot be pixel-identical to MATLAB.
    if cylinder_surface is not None:
        cylinder_surface.set_zorder(-19)
    if outer_shell is not None:
        outer_shell.set_zorder(-20)

    return {
        "outerShell": outer_shell,
        "pointCloud": cloud,
        "excludedCylinder": cylinder_surface,
        "cylinderCaps": caps,
        "centerMarker": center_marker,
        "centerText": center_text,
        "centerWorld": center_world,
        "outerRadius": outer_radius,
        "innerRadius": inner_radius,
        "pointCount": int(points_world.shape[0]),
    }


def show_goal_workspace_volume(ax, cfg, obstacle, return_details=False):
    """MATLAB show_goal_workspace_volume(ax,cfg,obstacle).

    Returns [left_cloud_handle,right_cloud_handle] by default. Pass
    return_details=True to preserve the earlier Python list-of-dicts API.
    """
    q_robot = _full_home_configuration(cfg)
    center_bodies = (
        str(cfg.manufacturer.leftWorkspaceCenterBody),
        str(cfg.manufacturer.rightWorkspaceCenterBody),
    )
    axis_bodies = (
        str(cfg.manufacturer.leftWorkspaceAxisBody),
        str(cfg.manufacturer.rightWorkspaceAxisBody),
    )
    arm_names = ("左臂", "右臂")
    arm_colors = (
        (0.10, 0.55, 1.00),
        (0.55, 0.20, 0.95),
    )
    details = [
        _draw_one_arm_workspace(
            ax, cfg, obstacle,
            center_bodies[index], axis_bodies[index],
            arm_names[index], arm_colors[index],
            q_robot=q_robot,
        )
        for index in range(2)
    ]
    if return_details:
        return details
    return [details[0]["pointCloud"], details[1]["pointCloud"]]
