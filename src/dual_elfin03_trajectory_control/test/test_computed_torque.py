# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import os
import sys
import unittest
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "src")))

from dual_elfin03_trajectory_control.computed_torque import (
    ComputedTorqueParameters, compute_computed_torque,
    interpolate_reference, validate_trajectory)


class ComputedTorqueParityTest(unittest.TestCase):
    def setUp(self):
        wn = np.asarray([20, 20, 20.5, 22.8, 22.2, 22.2] * 2, dtype=float)
        zeta = np.ones(12) * 1.1
        limit = np.asarray([104, 104, 69, 69, 34, 34] * 2, dtype=float)
        self.parameters = ComputedTorqueParameters(wn, zeta, -limit, limit)

    def test_yaml_matches_current_matlab_computed_torque_parameters(self):
        with open(os.path.join(
                HERE, "..", "config", "trajectory_control.yaml"), "r") as stream:
            config = yaml.safe_load(stream)["controller"]
        self.assertEqual(config["control_period"], .004)
        self.assertEqual(
            config["wn"],
            [20.0, 20.0, 20.5, 22.8, 22.2, 22.2,
             20.0, 20.0, 20.5, 22.8, 22.2, 22.2])
        self.assertEqual(config["zeta"], [1.1]*12)
        self.assertEqual(
            config["velocity_limits"],
            [2.983, 2.983, 2.983, 3.3155, 3.3155, 3.3155]*2)
        self.assertEqual(
            config["torque_max"], [104.0, 104.0, 69.0, 69.0, 34.0, 34.0]*2)
        self.assertEqual(
            config["torque_min"], [-104.0, -104.0, -69.0, -69.0, -34.0, -34.0]*2)

    def test_exact_simulink_equation_without_jeq_gain(self):
        mass = np.diag(np.arange(1.0, 13.0))
        nonlinear = np.linspace(-2.0, 2.0, 12)
        q = np.linspace(-0.1, 0.1, 12)
        dq = np.linspace(0.2, -0.2, 12)
        qd = q + 0.01
        dqd = dq - 0.02
        ddqd = np.linspace(-0.5, 0.5, 12)
        torque, detail = compute_computed_torque(
            mass, nonlinear, q, dq, qd, dqd, ddqd, self.parameters)
        acceleration = (ddqd + self.parameters.ksp * (qd - q)
                        + self.parameters.ksd * (dqd - dq))
        expected_unsaturated = np.dot(mass, acceleration) + nonlinear
        expected = np.clip(expected_unsaturated,
                           self.parameters.torque_min,
                           self.parameters.torque_max)
        np.testing.assert_allclose(detail["commanded_acceleration"], acceleration)
        np.testing.assert_allclose(torque, expected)

    def test_symmetric_per_arm_torque_limits(self):
        torque, detail = compute_computed_torque(
            np.eye(12), np.zeros(12), np.zeros(12), np.zeros(12),
            np.ones(12), np.zeros(12), np.zeros(12), self.parameters)
        np.testing.assert_allclose(torque, self.parameters.torque_max)
        self.assertTrue(np.all(detail["saturated"]))

    def test_stationary_hold_outputs_nonlinear_compensation(self):
        q = np.linspace(-0.3, 0.3, 12)
        nonlinear = np.linspace(-3.0, 3.0, 12)
        torque, detail = compute_computed_torque(
            np.eye(12), nonlinear, q, np.zeros(12),
            q, np.zeros(12), np.zeros(12), self.parameters)
        np.testing.assert_allclose(detail["commanded_acceleration"], 0.0)
        np.testing.assert_allclose(torque, nonlinear)

    def test_from_workspace_linear_interpolation_and_endpoint_hold(self):
        time = [0.0, 0.01]
        q = np.vstack((np.zeros(12), np.ones(12)))
        dq = 2.0 * q
        ddq = 3.0 * q
        middle = interpolate_reference(time, q, dq, ddq, 0.005)
        np.testing.assert_allclose(middle[0], 0.5)
        np.testing.assert_allclose(middle[1], 1.0)
        np.testing.assert_allclose(middle[2], 1.5)
        after = interpolate_reference(time, q, dq, ddq, 1.0)
        np.testing.assert_allclose(after[0], 1.0)

    def test_trajectory_requires_strict_time_and_all_three_references(self):
        q = np.zeros((2, 12))
        validate_trajectory([0.0, 0.01], q, q, q)
        with self.assertRaises(ValueError):
            validate_trajectory([0.0, 0.0], q, q, q)
        with self.assertRaises(ValueError):
            validate_trajectory([0.0, 0.01], q, q[:, :11], q)


if __name__ == "__main__":
    unittest.main()
