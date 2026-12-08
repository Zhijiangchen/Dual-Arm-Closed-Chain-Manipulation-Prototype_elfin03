#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import os
import sys
import unittest

import numpy as np
import yaml

PACKAGE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if PACKAGE not in sys.path:
    sys.path.insert(0, PACKAGE)

from dual_elfin03_closed_chain_transport.core import (  # noqa: E402
    ClosedChainTransportCoordinator, JdotQdotEstimator, ObjectQuinticReference,
    TransportStateIntegrator, activation_scale)


class TransportCoreTest(unittest.TestCase):
    def test_finite_repeats_finish_only_after_last_complete_path(self):
        ref = ObjectQuinticReference([[0, 0], [0, 0], [.1, -.1]],
                                     [2, 2], .1, .1, cycle_count=3)
        initial = np.eye(4)
        initial[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        for cycle in range(3):
            pose, velocity, accel, done = ref.step(cycle*ref.duration, initial)
            np.testing.assert_allclose(pose, initial)
            self.assertFalse(done)
            np.testing.assert_allclose(velocity, np.zeros(6))
            pose, _, _, done = ref.step(cycle*ref.duration+ref.duration/4, initial)
            np.testing.assert_allclose(pose[:3, :3], initial[:3, :3])
            self.assertGreater(pose[2, 3], 0)
            self.assertFalse(done)
        for time in (3*ref.duration, 4*ref.duration):
            pose, velocity, accel, done = ref.step(time, initial)
            self.assertTrue(done)
            np.testing.assert_allclose(pose, initial)
            np.testing.assert_allclose(velocity, np.zeros(6))
            np.testing.assert_allclose(accel, np.zeros(6))

    def test_finite_repeat_rejects_nonclosed_path_and_invalid_count(self):
        for count in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                ObjectQuinticReference([[0], [0], [.1]], [2], .1, .1, cycle_count=count)
        with self.assertRaises(ValueError):
            ObjectQuinticReference([[0], [0], [.1]], [2], .1, .1, cycle_count=2)
        with self.assertRaises(ValueError):
            ObjectQuinticReference([[0], [0], [0]], [2], .1, .1, loop=True, cycle_count=2)

    def test_strict_limit_rejects_instead_of_clipping_wrist(self):
        integrator = TransportStateIntegrator(.01, -np.ones(12), np.ones(12),
            np.ones(12)*2, np.ones(12)*4, stop_on_joint_limit=True)
        q = np.zeros(12); q[5] = .999
        dq = np.zeros(12); dq[5] = 1.
        integrator.step(np.zeros(12), q, dq, q, dq, np.zeros(12), True, True)
        with self.assertRaises(ValueError) as exc:
            integrator.step(np.zeros(12), q, dq, q, dq, np.zeros(12), True, False)
        self.assertIn('indices_1based=[6]', str(exc.exception))
        np.testing.assert_allclose(integrator.q_integrated, q)
        measured = q.copy(); measured[5] = 1.01
        with self.assertRaises(ValueError):
            integrator.step(np.zeros(12), measured, dq, q, dq, np.zeros(12), True, False)

    def test_closed_chain_parameter_contract(self):
        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(
                package_root, "config", "closed_chain_transport.yaml"), "r") as stream:
            config = yaml.safe_load(stream)["closed_chain_transport"]
        expected = {
            "control_period": .004, "plant_period": .001,
            "delta_position_columns": [[0.0, 0.0, 0.0, 0.0],
                                       [0.0, -.2, 0.0, .2],
                                       [.3, 0.0, -.3, 0.0]],
            "requested_segment_times": [8.0, 4.0, 8.0, 4.0],
            "loop": False,
            "max_cartesian_speed": .0234375,
            "max_cartesian_acceleration": .018,
            "object_xyz_world": [0.0, 0.0, .065],
            "object_rpy_world": [0.0, 0.0, 0.0],
            "relative_natural_frequency": [10, 10, 10, 1, 1, 1],
            "relative_damping_ratio": [2, 2, 2, 1.5, 1.5, 1.5],
            "absolute_natural_frequency": [6, 6, 6, 1, 1, 1],
            "absolute_damping_ratio": [2, 2, 2, 1.5, 1.5, 1.5],
            "damping_relative": .02, "damping_absolute": .03,
            "null_space_gain": 0.0, "null_space_damping": 0.0,
            "jdot_filter_cutoff_hz": 15.0,
            "relative_acceleration_filter_cutoff_hz": 15.0,
            "activation_ramp_duration": 0.0,
        }
        for name, value in expected.items():
            self.assertEqual(config[name], value, name)

    def test_transport_object_pose_matches_current_matlab_initialization(self):
        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(
                package_root, "config", "closed_chain_transport.yaml"), "r") as stream:
            config = yaml.safe_load(stream)["closed_chain_transport"]
        # grasp_transport_plan_control/initial_grasp_control.m:
        # objectXYZWorld = [0.0; 0; 0.065], objectRPYWorld = [0; 0; 0].
        np.testing.assert_allclose(
            config["object_xyz_world"], [0.0, 0.0, 0.065], atol=0.0)
        np.testing.assert_allclose(
            config["object_rpy_world"], [0.0, 0.0, 0.0], atol=0.0)

    def test_activation_scale_is_quintic_and_has_zero_endpoint_velocity(self):
        self.assertEqual(activation_scale(0.0, 2.0), 0.0)
        self.assertAlmostEqual(activation_scale(1.0, 2.0), 0.5)
        self.assertEqual(activation_scale(2.0, 2.0), 1.0)

    def test_three_segment_quintic_has_matlab_junction_contract(self):
        deltas = np.asarray([[0.0, 0.0, 0.0],
                             [0.0, -0.2, 0.0],
                             [0.3, 0.0, -0.3]])
        reference = ObjectQuinticReference(deltas, [8.0, 4.0, 8.0],
                                            0.0234375, 0.018)
        # MATLAB column vectors are the three path segments.
        np.testing.assert_allclose(reference.segment_times, [24.0, 16.0, 24.0])
        initial = np.eye(4)
        initial[:3, 3] = [0.0, 0.0, 0.065]
        pose, twist, acceleration, finished = reference.step(24.0, initial)
        np.testing.assert_allclose(pose[:3, 3], [0.0, 0.0, 0.365])
        np.testing.assert_allclose(twist, np.zeros(6), atol=1.0e-14)
        np.testing.assert_allclose(acceleration, np.zeros(6), atol=1.0e-14)
        self.assertFalse(finished)
        pose, twist, acceleration, finished = reference.step(64.0, initial)
        np.testing.assert_allclose(pose[:3, 3], [0.0, -0.2, 0.065])
        self.assertTrue(finished)

    def test_four_segment_closed_path_can_loop_without_endpoint_jump(self):
        deltas = np.asarray([[0.0, 0.0, 0.0, 0.0],
                             [0.0, -0.2, 0.0, 0.2],
                             [0.3, 0.0, -0.3, 0.0]])
        reference = ObjectQuinticReference(
            deltas, [8.0, 4.0, 8.0, 4.0], 0.0234375, 0.018,
            loop=True)
        np.testing.assert_allclose(reference.segment_times,
                                   [24.0, 16.0, 24.0, 16.0])
        initial = np.eye(4)
        initial[:3, 3] = [0.0, 0.0, 0.065]
        before, _, _, finished = reference.step(reference.duration-1.0e-9, initial)
        boundary, twist, acceleration, finished_boundary = reference.step(
            reference.duration, initial)
        np.testing.assert_allclose(before[:3, 3], initial[:3, 3], atol=1.0e-9)
        np.testing.assert_allclose(boundary, initial, atol=1.0e-14)
        np.testing.assert_allclose(twist, np.zeros(6), atol=1.0e-14)
        np.testing.assert_allclose(acceleration, np.zeros(6), atol=1.0e-14)
        self.assertFalse(finished)
        self.assertFalse(finished_boundary)
        second_cycle_lift, _, _, _ = reference.step(
            reference.duration+reference.segment_times[0], initial)
        np.testing.assert_allclose(second_cycle_lift[:3, 3],
                                   [0.0, 0.0, 0.365])

    def test_loop_rejects_a_path_with_nonzero_net_displacement(self):
        with self.assertRaises(ValueError):
            ObjectQuinticReference(
                np.asarray([[0.1], [0.0], [0.0]]), [2.0],
                0.1, 0.1, loop=True)

    def test_coordinator_preserves_relative_task_as_priority_one(self):
        coordinator = ClosedChainTransportCoordinator(
            np.eye(6), np.eye(6), 0.02, np.eye(6), np.eye(6),
            0.03, 0.0, 0.0)
        jr = np.hstack((np.eye(6), -np.eye(6)))
        ja = np.hstack((np.eye(6), np.zeros((6, 6))))
        result = coordinator.step(
            True, jr, ja, np.zeros(6), np.zeros(6), np.zeros(6),
            np.zeros(6), np.ones(6), np.zeros(6), np.zeros(6),
            np.zeros(6), np.zeros(6), np.zeros(6),
            np.zeros(12), np.zeros(12), -10.0*np.ones(12), 10.0*np.ones(12))
        self.assertLess(np.linalg.norm(np.dot(jr, result[0])-np.ones(6)), 1.0e-3)

    def test_integrator_shadows_then_takes_over_without_jump(self):
        integrator = TransportStateIntegrator(
            0.001, -np.ones(12), np.ones(12),
            2.0*np.ones(12), 4.0*np.ones(12))
        q0 = 0.1*np.ones(12)
        dq0 = 0.2*np.ones(12)
        before = integrator.step(np.ones(12), q0, dq0, q0, dq0,
                                 np.zeros(12), False, False)
        np.testing.assert_allclose(before[0], q0)
        entry = integrator.step(np.ones(12), q0, dq0, q0, dq0,
                                np.zeros(12), True, True)
        np.testing.assert_allclose(entry[0], q0)
        np.testing.assert_allclose(entry[1], dq0)
        active = integrator.step(np.ones(12), q0, dq0, q0, dq0,
                                 np.zeros(12), True, False)
        np.testing.assert_allclose(active[1], dq0+0.001*np.ones(12))

    def test_jdot_uses_new_feedback_timestamp_instead_of_simulation_plant_period(self):
        """A 20 ms hardware sample must not be differentiated as a 1 ms sample."""
        nominal_period = 0.004
        alpha = np.exp(-2.0*np.pi*15.0*nominal_period)
        estimator = JdotQdotEstimator(nominal_period, alpha)
        zeros = np.zeros((6, 12))
        dq = np.ones(12)
        estimator.step(zeros, zeros, dq, True, True)

        # Repeated reads of the same joint-state sample do not alter either
        # the previous Jacobian or the filter state.
        repeated = estimator.step(
            np.ones((6, 12))*0.02, zeros, dq, True, False,
            sample_period=0.020, update=False)
        np.testing.assert_allclose(repeated[0], np.zeros(6))

        updated = estimator.step(
            np.ones((6, 12))*0.02, zeros, dq, True, False,
            sample_period=0.020, update=True)
        dynamic_alpha = alpha**(0.020/nominal_period)
        expected = (1.0-dynamic_alpha)*12.0
        np.testing.assert_allclose(updated[0], expected*np.ones(6))


if __name__ == "__main__":
    unittest.main()
