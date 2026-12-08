from __future__ import absolute_import, division, print_function

import ast
import io
import os
import unittest

import numpy as np

from dual_elfin03_planner.config_node import ConfigNode

try:
    from dual_elfin03_planner.elfin03_ik import create_seeds, halton_samples
except ImportError:
    # Windows host CI has no Pinocchio; these numerical seed tests run in the
    # Melodic container, while the source-structure tests remain host-runnable.
    create_seeds = None
    halton_samples = None


class DualIkMatlabParityTest(unittest.TestCase):
    """防止双臂 IK 再次退化为与 MATLAB 不同的堆叠同步求解。"""

    @classmethod
    def setUpClass(cls):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        cls.path = os.path.join(
            root, "src", "dual_elfin03_planner", "dual_inverse_kinematics.py")
        with io.open(cls.path, "r", encoding="utf-8") as stream:
            cls.source = stream.read()
        cls.tree = ast.parse(cls.source)

    def test_left_solution_is_right_solver_initial_guess(self):
        self.assertIn("q_left, left_info = pinocchio_iterative_ik", self.source)
        self.assertIn(
            "cfg, right_goal, q_left, options.weights", self.source)
        self.assertLess(
            self.source.index("q_left, left_info = pinocchio_iterative_ik"),
            self.source.index("q_candidate, right_info = pinocchio_iterative_ik"),
        )

    def test_both_calls_select_explicit_tcp_frames(self):
        self.assertIn("left_options.eeName = str(cfg.leftEEName)", self.source)
        self.assertIn("right_options.eeName = str(cfg.rightEEName)", self.source)

    def test_no_stacked_dual_jacobian_solver_remains(self):
        self.assertNotIn("np.vstack(jacobians)", self.source)
        self.assertNotIn("stacked_weights", self.source)

    def test_matlab_validation_and_selection_stages_remain(self):
        required_calls = {
            "dual_elfin03_fk",
            "evaluate_state_validity",
            "candidate_score",
            "select_distinct_goal_candidates",
            "classify_failure",
        }
        actual_calls = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                actual_calls.add(node.func.id)
        self.assertTrue(required_calls.issubset(actual_calls))

    @unittest.skipIf(create_seeds is None, "Pinocchio is not installed")
    def test_dual_arm_branch_seeds_are_twenty_by_twelve(self):
        cfg = ConfigNode.from_mapping({
            "nq": 12,
            "nqPerArm": 6,
            "qPlanMin": [-6.28] * 12,
            "qPlanMax": [6.28] * 12,
            "qHome": [0.0] * 12,
        })
        options = ConfigNode.from_mapping({
            "initialGuess": np.zeros(12),
            "maxSeedConfigurations": 21,
            "useLowDiscrepancySeeds": True,
            "randomSeed": 1,
        })
        seeds = create_seeds(cfg, options)
        self.assertEqual(seeds.shape, (21, 12))
        # qStart/qHome/midpoint collapse to one stable row. MATLAB then emits
        # ten left-only templates followed by ten right-only templates.
        np.testing.assert_allclose(seeds[0], 0.0)
        self.assertTrue(np.allclose(seeds[1:11, 6:12], 0.0))
        self.assertTrue(np.allclose(seeds[11:21, 0:6], 0.0))
        self.assertTrue(np.any(np.abs(seeds[1:11, 0:6]) > 0.0))
        self.assertTrue(np.any(np.abs(seeds[11:21, 6:12]) > 0.0))

    @unittest.skipIf(halton_samples is None, "Pinocchio is not installed")
    def test_halton_supports_matlab_dual_arm_dimension(self):
        samples = halton_samples(3, 12, 1)
        self.assertEqual(samples.shape, (3, 12))
        self.assertTrue(np.all(samples > 0.0))
        self.assertTrue(np.all(samples < 1.0))


if __name__ == "__main__":
    unittest.main()
