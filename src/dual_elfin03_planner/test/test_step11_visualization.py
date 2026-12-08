# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import os
import unittest

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from dual_elfin03_planner.config_node import ConfigNode
from dual_elfin03_planner.visualization.common import (
    box_vertices,
    calculate_workspace_plot_limits,
    densify_joint_path,
    format_joint_angle_text,
    validate_plot_limits,
)
from dual_elfin03_planner.visualization.show_harvest_workspace import (
    show_harvest_workspace,
)
from dual_elfin03_planner.visualization.show_goal_workspace_volume import (
    show_goal_workspace_volume,
)


class _Placement(object):
    def __init__(self, translation):
        self.translation = np.asarray(translation, dtype=float)
        self.rotation = np.eye(3)


class _DualRobot(object):
    _POSITIONS = {
        "left_center": [-0.50, 0.0, 0.20],
        "right_center": [0.50, 0.0, 0.20],
        "left_axis": [-0.50, 0.0, 0.0],
        "right_axis": [0.50, 0.0, 0.0],
        "left_flange": [-0.60, 0.0, 0.20],
        "right_flange": [0.60, 0.0, 0.20],
        "left_tcp": [-0.65, 0.0, 0.20],
        "right_tcp": [0.65, 0.0, 0.20],
    }

    def world_frame_placement(self, _q, frame_name):
        return _Placement(self._POSITIONS[str(frame_name)])


class VisualizationHelperTest(unittest.TestCase):
    def test_densify_joint_path(self):
        path = np.asarray([[0.0, 0.0], [0.3, -0.1]])
        dense = densify_joint_path(path, 0.1)
        self.assertTrue(np.allclose(dense[0], path[0]))
        self.assertTrue(np.allclose(dense[-1], path[-1]))
        self.assertLessEqual(np.max(np.abs(np.diff(dense, axis=0))), 0.1 + 1e-12)

    def test_box_vertices_transform(self):
        transform = np.eye(4)
        transform[:3, 3] = [1.0, 2.0, 3.0]
        vertices = box_vertices([2.0, 4.0, 6.0], transform)
        self.assertTrue(np.allclose(np.mean(vertices, axis=0), [1.0, 2.0, 3.0]))
        self.assertTrue(np.allclose(np.ptp(vertices, axis=0), [2.0, 4.0, 6.0]))

    def test_harvest_workspace_artist(self):
        import matplotlib.pyplot as plt
        cfg = ConfigNode.from_mapping({
            "environment": {
                "harvestRegion": {
                    "enabled": True,
                    "name": "harvest_workspace",
                    "size": [0.3, 0.4, 0.75],
                    "xyz": [0.35, -0.3, 0.425],
                    "rpy": [0.0, 0.0, 0.0],
                    "color": [0.15, 0.85, 0.45],
                    "faceAlpha": 0.16,
                    "edgeAlpha": 0.65,
                }
            }
        })
        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        handle = show_harvest_workspace(ax, cfg)
        self.assertIsNotNone(handle)
        plt.close(figure)

    def test_dual_workspace_draws_both_arms_and_limits_include_both(self):
        import matplotlib.pyplot as plt
        cfg = ConfigNode.from_mapping({
            "qHome": [0.0] * 12,
            "nq": 12,
            "leftFlangeName": "left_flange",
            "rightFlangeName": "right_flange",
            "leftEEName": "left_tcp",
            "rightEEName": "right_tcp",
            "toolCollision": {"radius": 0.01},
            "manufacturer": {
                "leftWorkspaceCenterBody": "left_center",
                "rightWorkspaceCenterBody": "right_center",
                "leftWorkspaceAxisBody": "left_axis",
                "rightWorkspaceAxisBody": "right_axis",
                "maximumReach": 0.61,
                "workspaceInnerCylinderRadius": 0.0575,
            },
        })
        cfg.robot = _DualRobot()
        obstacle = ConfigNode.from_mapping({
            "checkEnvironment": False,
            "env": [],
            "fixed": {"metadata": []},
        })
        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        handles = show_goal_workspace_volume(
            ax, cfg, obstacle, return_details=True)
        self.assertEqual(len(handles), 2)
        np.testing.assert_allclose(handles[0]["centerWorld"], [-0.50, 0.0, 0.20])
        np.testing.assert_allclose(handles[1]["centerWorld"], [0.50, 0.0, 0.20])
        limits = calculate_workspace_plot_limits(cfg, [[0.0, 0.0, 0.0]])
        self.assertLess(limits[0, 0], -1.1)
        self.assertGreater(limits[0, 1], 1.1)
        plt.close(figure)

    def test_format_and_limits(self):
        text = format_joint_angle_text([0.0, np.pi / 2.0])
        self.assertIn("q2", text)
        limits = validate_plot_limits([[0, 1], [-1, 1], [0, 2]])
        self.assertEqual(limits.shape, (3, 2))


if __name__ == "__main__":
    unittest.main()
