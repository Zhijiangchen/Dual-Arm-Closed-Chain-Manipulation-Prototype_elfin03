from __future__ import absolute_import, division, print_function

import unittest
import os
import sys
import importlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "src")))

from dual_elfin03_planner.config_node import ConfigNode
planner = importlib.import_module(
    "dual_elfin03_planner.plan_rrt_trajectory_fast")


class DualAsynchronousArrivalTest(unittest.TestCase):
    def test_left_leads_and_right_is_delayed_with_revalidation(self):
        cfg = ConfigNode.from_mapping({
            "nq": 12,
            "leftJointIndices": list(range(1, 7)),
            "rightJointIndices": list(range(7, 13)),
        })
        position = np.vstack((np.zeros(12), np.ones(12), 2.0 * np.ones(12)))
        trajectory = ConfigNode.from_mapping({
            "time": np.asarray([0.0, 1.0, 2.0]),
            "position": position,
            "velocity": np.ones((3, 12)),
            "acceleration": np.ones((3, 12)),
            "sampleTime": 1.0,
        })
        obstacle = ConfigNode.from_mapping({"maxJointStep": np.ones(12)})
        calls = []
        original = planner.rrt_validate_path

        def fake_validate(path, supplied_obstacle, budget):
            calls.append((np.asarray(path).copy(), supplied_obstacle, budget))
            return True, ConfigNode.from_mapping({"reason": "valid"})

        planner.rrt_validate_path = fake_validate
        try:
            output, report = planner.apply_asynchronous_arrival(
                trajectory, cfg, obstacle, "left", 2.0, 10.0, 3.0)
        finally:
            planner.rrt_validate_path = original

        self.assertTrue(report.enabled)
        self.assertEqual(output.position.shape, (5, 12))
        np.testing.assert_allclose(output.position[:, 0], [0, 1, 2, 2, 2])
        np.testing.assert_allclose(output.position[:, 6], [0, 0, 0, 1, 2])
        self.assertEqual(len(calls), 1)
        self.assertEqual(report.followingArrivalTime, 4.0)


if __name__ == "__main__":
    unittest.main()
