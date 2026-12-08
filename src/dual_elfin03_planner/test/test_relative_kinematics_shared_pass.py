from __future__ import absolute_import, division, print_function

import os
import unittest

import numpy as np

try:
    import pinocchio  # noqa: F401
    PINOCCHIO_AVAILABLE = True
except ImportError:
    PINOCCHIO_AVAILABLE = False

if PINOCCHIO_AVAILABLE:
    from dual_elfin03_planner.dual_arm_efin3_config import dual_arm_efin3_config
    from dual_elfin03_planner.kinematics_utils import se3_to_matrix
    from dual_elfin03_planner.relative_kinematics import (
        dual_relative_kinematics, jacobian_vw, skew3)


@unittest.skipUnless(PINOCCHIO_AVAILABLE, "Pinocchio is required")
class SharedPassRelativeKinematicsTest(unittest.TestCase):
    def test_matches_independent_matlab_equivalent_queries(self):
        package_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        source_dir = os.path.dirname(package_dir)
        cfg = dual_arm_efin3_config(
            mounting_mode="table",
            yaml_path=os.path.join(
                package_dir, "config", "dual_arm_efin3_config.yaml"),
            urdf_path=os.path.join(
                source_dir, "dual_elfin03_description", "urdf",
                "dual_arm_elfin3.urdf"))
        q = cfg.qPlanningStart.copy()
        actual = dual_relative_kinematics(
            cfg.robot, q, cfg.leftEEName, cfg.rightEEName)
        world_left = cfg.robot.world_frame_placement(q, cfg.leftEEName)
        world_right = cfg.robot.world_frame_placement(q, cfg.rightEEName)
        left_matrix = se3_to_matrix(world_left)
        right_matrix = se3_to_matrix(world_right)
        left_jacobian = jacobian_vw(cfg.robot, q, cfg.leftEEName)
        right_jacobian = jacobian_vw(cfg.robot, q, cfg.rightEEName)
        gamma = np.zeros((6, 6))
        gamma[:3, 3:] = skew3(
            right_matrix[:3, 3]-left_matrix[:3, 3])
        omega = np.zeros((6, 6))
        omega[:3, :3] = left_matrix[:3, :3].T
        omega[3:, 3:] = left_matrix[:3, :3].T
        relative_jacobian = np.dot(
            omega, np.dot(gamma-np.eye(6), left_jacobian)+right_jacobian)
        expected = (
            se3_to_matrix(world_left.inverse()*world_right),
            relative_jacobian, left_matrix, right_matrix,
            left_jacobian, right_jacobian)
        np.testing.assert_allclose(actual[0], expected[0], atol=1.0e-12)
        np.testing.assert_allclose(actual[1], expected[1], atol=1.0e-12)
        np.testing.assert_allclose(actual[2], expected[2], atol=1.0e-12)
        np.testing.assert_allclose(actual[3], expected[3], atol=1.0e-12)
        np.testing.assert_allclose(actual[4], expected[4], atol=1.0e-12)
        np.testing.assert_allclose(actual[5], expected[5], atol=1.0e-12)


if __name__ == "__main__":
    unittest.main()
