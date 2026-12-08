# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import ast
import io
import os
import unittest

import numpy as np

from dual_elfin03_planner.metric import (
    path_length,
    weighted_distance,
)
from dual_elfin03_planner.config_node import ConfigNode
from dual_elfin03_planner.rrt_sample import (
    make_random_state,
    rrt_sample,
)
from dual_elfin03_planner.rrt_Steer import (
    rrt_steer,
)
from dual_elfin03_planner.rrt_ShortcutPath import (
    _stable_descending_order,
)
from dual_elfin03_planner.tree import (
    RRT_Nearest,
    RRT_TracePath,
    Tree,
    rrt_nearest,
    rrt_trace_path,
)


def _load_goal_candidate_ordering():
    path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "src", "dual_elfin03_planner",
        "plan_world_target_rrt.py"))
    with io.open(path, "r", encoding="utf-8") as stream:
        tree = ast.parse(stream.read(), filename=path)
    names = {"joint_motion_time_lower_bound", "prioritize_base_branches"}
    selected = [node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in names]
    try:
        module = ast.Module(body=selected, type_ignores=[])
    except TypeError:  # Python 2.7 / ROS Melodic AST API
        module = ast.Module(selected)
    namespace = {"np": np}
    exec(compile(module, path, "exec"), namespace)
    return namespace["prioritize_base_branches"]


prioritize_base_branches = _load_goal_candidate_ordering()


class RRTPrimitiveTest(unittest.TestCase):
    def test_melodic_compatible_stable_descending_order(self):
        order = _stable_descending_order([2.0, 2.0, 3.0, 2.0])
        self.assertEqual(order.tolist(), [2, 0, 1, 3])

    @staticmethod
    def _branch_config():
        return ConfigNode.from_mapping({
            "nq": 12,
            "leftJointIndices": list(range(6)),
            "rightJointIndices": list(range(6, 12)),
            "qPlanMin": (-np.pi * np.ones(12)).tolist(),
            "qPlanMax": (np.pi * np.ones(12)).tolist(),
            "qdPlanMax": np.ones(12).tolist(),
            "qddSoftMax": np.ones(12).tolist(),
            "ik": {"preferredBaseBranchChange": np.deg2rad(100.0)},
        })

    def test_base_branch_priority_checks_both_arms(self):
        cfg = self._branch_config()
        q_start = np.zeros(12)
        right_far = np.zeros(12)
        right_far[6] = np.deg2rad(101.0)
        both_left_near = np.zeros(12)
        both_left_near[0] = np.deg2rad(99.0)
        both_left_near[1] = np.deg2rad(150.0)
        ordered, order = prioritize_base_branches(
            np.vstack((right_far, both_left_near)), q_start, cfg)
        self.assertEqual(order.tolist(), [1, 0])
        np.testing.assert_allclose(ordered[0], both_left_near)

    def test_base_branch_priority_uses_wrapped_j1_difference(self):
        cfg = self._branch_config()
        q_start = np.zeros(12)
        q_start[0] = np.deg2rad(-179.0)
        wrapped_near = np.zeros(12)
        wrapped_near[0] = np.deg2rad(179.0)
        ordinary_far = np.zeros(12)
        ordinary_far[0] = np.deg2rad(-60.0)
        ordered, order = prioritize_base_branches(
            np.vstack((ordinary_far, wrapped_near)), q_start, cfg)
        self.assertEqual(order.tolist(), [1, 0])
        np.testing.assert_allclose(ordered[0], wrapped_near)

    def test_distance_and_path_length(self):
        weight = np.asarray([1.0, 1.0])
        self.assertAlmostEqual(
            weighted_distance(
                [0.0, 0.0],
                [3.0, 4.0],
                weight,
            ),
            5.0,
        )
        self.assertAlmostEqual(
            path_length(
                [
                    [0.0, 0.0],
                    [3.0, 4.0],
                    [6.0, 8.0],
                ],
                weight,
            ),
            10.0,
        )

    def test_steer(self):
        q_new = rrt_steer(
            [0.0, 0.0],
            [3.0, 4.0],
            2.5,
            [1.0, 1.0],
        )
        np.testing.assert_allclose(
            q_new,
            [1.5, 2.0],
        )

    def test_goal_bias(self):
        random_state = make_random_state(1)
        q = rrt_sample(
            1,
            [-1.0, -1.0],
            [1.0, 1.0],
            [0.2, -0.3],
            1.0,
            random_state,
        )
        np.testing.assert_allclose(
            q,
            [0.2, -0.3],
        )

    def test_tree_indices(self):
        tree = Tree([0.0, 0.0])
        first = tree.add([1.0, 0.0], 0)
        second = tree.add([1.0, 1.0], first)

        index, _ = rrt_nearest(
            tree,
            [0.9, 0.1],
            [1.0, 1.0],
        )
        self.assertEqual(index, 1)

        path = rrt_trace_path(
            tree,
            second,
        )
        np.testing.assert_allclose(
            path,
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
            ],
        )

        graph = {
            "V": tree.V,
            "parent": np.asarray(
                [0, 1, 2],
                dtype=int,
            ),
        }
        self.assertEqual(
            RRT_Nearest(
                graph,
                [0.9, 0.1],
                [1.0, 1.0],
            ),
            2,
        )
        np.testing.assert_allclose(
            RRT_TracePath(graph, 3),
            path,
        )


if __name__ == "__main__":
    unittest.main()
