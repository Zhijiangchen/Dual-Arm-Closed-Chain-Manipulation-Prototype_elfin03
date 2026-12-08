from __future__ import absolute_import, division, print_function
import unittest
import numpy as np
from dual_elfin03_adaptive_compliance.core import (
    AdaptiveAdmittanceIdentifier, ContactDetector, FTPreprocessor,
    GraspAdmittance)


class AdaptiveComplianceTests(unittest.TestCase):
    def test_tare_and_filter_are_simulink_equivalent(self):
        block = FTPreprocessor(0.5, [0, 0, 1], 1.0)
        block.step([0, 0, 2, 0, 0, 0], True, True)
        wrench, force = block.step([0, 0, 4, 0, 0, 0], True)
        np.testing.assert_allclose(wrench, 0.0)
        wrench, force = block.step([0, 0, 5, 0, 0, 0], False)
        self.assertAlmostEqual(force, 1.0)

    def test_contact_hysteresis(self):
        detector = ContactDetector(1.0, 0.5, .008, .008, .004)
        self.assertFalse(detector.step(1.2, True))
        self.assertTrue(detector.step(1.2, True))
        self.assertTrue(detector.step(0.1, True))
        self.assertFalse(detector.step(0.1, True))

    def test_admittance_limits(self):
        block = GraspAdmittance(.004, .8, .5, 0, .005, .0003)
        for _ in range(100):
            x, v, _ = block.step(True, False, 25, 0, 2, 1200)
        self.assertLessEqual(x, .005)
        self.assertLessEqual(abs(v), .0003)

    def test_admittance_settling_limit_collapses_velocity_near_target(self):
        block = GraspAdmittance(
            .004, .8, .5, 0, .005, .00015,
            settling_force_band=.1, settling_velocity_gain=2.0e-5)
        block.v = .00015

        _, velocity, _ = block.step(
            True, False, 25.0, 26.0, 2500.0, 20000.0,
            settling=True)
        self.assertLessEqual(abs(velocity), 1.8e-5 + 1.0e-12)

        _, velocity, _ = block.step(
            True, False, 25.0, 25.05, 2500.0, 20000.0,
            settling=True)
        self.assertAlmostEqual(velocity, 0.0, places=15)

    def test_admittance_settling_capture_holds_until_delayed_plant_settles(self):
        block = GraspAdmittance(
            .1, .8, .5, 0, .005, .00015,
            settling_force_band=.1, settling_velocity_gain=2.0e-5,
            settling_hold_duration=1.0)
        block.x = .002
        block.v = .0001

        _, velocity, _ = block.step(
            True, False, 25.0, 25.05, 50.0, 1800.0,
            settling=True)
        self.assertAlmostEqual(velocity, 0.0, places=15)

        # A delayed force excursion must not immediately restart motion.
        for _ in range(8):
            _, velocity, _ = block.step(
                True, False, 25.0, 25.3, 50.0, 1800.0,
                settling=True)
            self.assertAlmostEqual(velocity, 0.0, places=15)

        # Once the one-second dwell expires outside tolerance, correction
        # resumes instead of falsely declaring the grasp stable.
        for _ in range(2):
            _, velocity, _ = block.step(
                True, False, 25.0, 25.3, 50.0, 1800.0,
                settling=True)
        self.assertGreater(abs(velocity), 0.0)

    def test_bounded_identifier_supports_matlab_second_order_model(self):
        phi = np.asarray([[1., 0., 0.], [0., 1., 0.],
                          [0., 0., 1.], [1., 1., 1.]])
        y = np.dot(phi, [2., 3., 4.])
        result = AdaptiveAdmittanceIdentifier._bounded_ridge(
            phi, y, np.zeros(3), 1e-9, np.zeros(3), np.ones(3)*10)
        np.testing.assert_allclose(result, [2., 3., 4.], atol=1e-6)

    def test_identifier_uses_matlab_me_be_ke_admittance_equations(self):
        params = {
            "window_size": 1, "minimum_samples": 1, "update_decimation": 1,
            "control_period": .004,
            "initial_environment_mass": 2.0,
            "initial_environment_damping": 0.0,
            "initial_environment_stiffness": 1000.0,
            "identification_acceleration_cutoff_hz": 3.0,
            "identification_displacement_threshold": 0.0,
            "identification_velocity_threshold": 0.0,
            "environment_mass_min": 2.0, "environment_mass_max": 2.0,
            "environment_damping_min": 0.0, "environment_damping_max": 0.0,
            "environment_stiffness_min": 1000.0,
            "environment_stiffness_max": 1000.0,
            "ridge": 1e-3, "natural_frequency": 1.0, "damping_ratio": 1.0,
            "mass_min": 0.2, "mass_max": 1.0,
            "damping_min": 0.0, "damping_max": 10000.0,
            "parameter_filter_gain": 1.0,
            "mass_initial": 2.0, "damping_initial": 1200.0,
        }
        identifier = AdaptiveAdmittanceIdentifier(params)
        mass, damping, theta = identifier.step(
            True, False, 1.0, 0.0, 0.0, 1000.0, 0.0)
        np.testing.assert_allclose(theta, [2.0, 0.0, 1000.0])
        # Md=clip(Ke/wn^2-Me)=clip(998)=1; Bd uses (Md+Me), exactly
        # as the generated AdaptiveAdmittanceParameters block.
        self.assertEqual(mass, 1.0)
        self.assertEqual(damping, 6.0)


if __name__ == "__main__":
    unittest.main()
