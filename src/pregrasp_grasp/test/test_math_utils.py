from __future__ import absolute_import, division, print_function

import os
import sys
import unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "src")))

from pregrasp_grasp.math_utils import (
    dls_pinv, pose_error_current_desired, quintic_scaling,
    relative_twist_from_absolute, skew3, so3_log)


class PregraspGraspMathTests(unittest.TestCase):
    def test_quintic_boundary_contract(self):
        self.assertEqual(quintic_scaling(0.0, 2.0), (0.0, 0.0, 0.0))
        self.assertEqual(quintic_scaling(2.0, 2.0), (1.0, 0.0, 0.0))
        position, velocity, acceleration = quintic_scaling(1.0, 2.0)
        self.assertAlmostEqual(position, 0.5)
        self.assertAlmostEqual(acceleration, 0.0)
        self.assertGreater(velocity, 0.0)

    def test_dls_matches_matlab_expression(self):
        jacobian = np.asarray([[1.0, 2.0], [0.5, -1.0]])
        damping = 0.02
        expected = np.dot(jacobian.T, np.linalg.inv(
            np.dot(jacobian, jacobian.T)+damping**2*np.eye(2)))
        np.testing.assert_allclose(dls_pinv(jacobian, damping), expected)

    def test_so3_and_pose_error_current_minus_desired(self):
        angle = 0.2
        rotation = np.asarray([[np.cos(angle), -np.sin(angle), 0.0],
                               [np.sin(angle), np.cos(angle), 0.0],
                               [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(so3_log(rotation), [0.0, 0.0, angle])
        actual = np.eye(4); desired = np.eye(4)
        actual[:3, 3] = [0.1, -0.2, 0.3]
        np.testing.assert_allclose(
            pose_error_current_desired(actual, desired)[:3], actual[:3, 3])

    def test_skew_and_relative_twist(self):
        vector = np.asarray([0.2, -0.4, 0.5])
        test = np.asarray([-0.1, 0.3, 0.7])
        np.testing.assert_allclose(np.dot(skew3(vector), test), np.cross(vector, test))
        transform = np.eye(4)
        np.testing.assert_allclose(
            relative_twist_from_absolute(transform, transform, np.zeros(6), np.ones(6)),
            np.ones(6))


if __name__ == "__main__":
    unittest.main()
