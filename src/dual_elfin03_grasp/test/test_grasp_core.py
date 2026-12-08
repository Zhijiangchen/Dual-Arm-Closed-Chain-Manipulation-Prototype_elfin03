from __future__ import absolute_import, division, print_function
import os
import unittest
import xml.etree.ElementTree as ET
import numpy as np
import yaml
from dual_elfin03_grasp.core import (
    GraspReferenceGenerator, GraspSupervisor,
    adaptive_identification_enabled, quintic_scaling)
from dual_elfin03_grasp.stage12_reference import (
    retime_reference, retime_reference_to_velocity_limits)


class GraspCoreTests(unittest.TestCase):
    def test_matlab_grasp_control_parameter_contract(self):
        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(package_root, "config", "grasp.yaml"), "r") as stream:
            config = yaml.safe_load(stream)["grasp_control"]
        expected = {
            "control_period": .004, "plant_period": .001,
            "tare_duration": .30, "touch_force_on": 1.0,
            "touch_force_off": .5, "contact_confirm_time": .05,
            "contact_lost_time": .10, "both_contact_settle_time": .15,
            "hold_force": 25.0, "force_ramp_duration": 3.0,
            # The final experiment accepts the user-selected +/-0.5 N band.
            # This remains the single supervisor tolerance for simulation and
            # hardware; the real settling envelope must match it below.
            "force_tolerance": .5, "force_balance_tolerance": 2.0,
            "hard_force_limit": 40.0, "extra_search_distance": .025,
            "search_duration": 12.5, "absolute_pose_tolerance": .003,
            "relative_pose_tolerance": .005, "grasp_confirm_time": 2.0,
            "acceleration_filter_cutoff_hz": 15.0,
            "acceleration_limit_peak_scale": 1.5,
            "acceleration_limit_floor": 1.0,
        }
        for name, value in expected.items():
            self.assertEqual(config[name], value, name)
        expected_admittance = {
            "mass_initial": 2.0, "damping_initial": 1200.0,
            "force_rate_gain": 1.5, "force_rate_cutoff_hz": 5.0,
            "virtual_stiffness": 0.0, "delta_max": .005,
            "delta_velocity_max": .00045,
            "delta_velocity_tolerance": .0002,
            "force_balance_gain": 2.0e-5, "force_balance_deadband": .2,
            "balance_velocity_max": 1.0e-4, "balance_max": .001,
        }
        for name, value in expected_admittance.items():
            self.assertEqual(config["admittance"][name], value, name)
        self.assertEqual(
            config["task_control"]["absolute_feedback_diagonal"],
            [3, 3, 3, 2, 2, 2])
        self.assertEqual(
            config["task_control"]["relative_feedback_diagonal"],
            [4, 4, 4, 3, 3, 3])
        self.assertEqual(config["task_control"]["damping_absolute"], .03)
        self.assertEqual(config["task_control"]["damping_relative"], .03)
        self.assertEqual(config["task_control"]["null_space_gain"], 0.0)
        expected_adaptive = {
            "enabled": True, "window_size": 100, "update_decimation": 5,
            "minimum_samples": 10, "ridge": .001,
            "initial_environment_mass": .5,
            "initial_environment_damping": 100.0,
            "initial_environment_stiffness": 10000.0,
            "identification_acceleration_cutoff_hz": 3.0,
            "identification_displacement_threshold": 1.0e-5,
            "identification_velocity_threshold": 1.0e-4,
            "environment_mass_min": 0.0, "environment_mass_max": 10.0,
            "environment_damping_min": 0.0,
            "environment_damping_max": 3000.0,
            "environment_stiffness_min": 100.0,
            "environment_stiffness_max": 200000.0,
            "natural_frequency": 10.0, "damping_ratio": 1.2,
            "mass_min": .2, "mass_max": 4000.0,
            "damping_min": 50.0, "damping_max": 80000.0,
            "parameter_filter_gain": .03,
            "update_during_transport": False,
        }
        for name, value in expected_adaptive.items():
            self.assertEqual(config["adaptive"][name], value, name)

    def test_real_contact_search_has_per_arm_twenty_five_mm_range_at_original_peak_speed(self):
        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(package_root, "config", "grasp.yaml"), "r") as stream:
            config = yaml.safe_load(stream)["grasp_control"]
        self.assertAlmostEqual(float(config["extra_search_distance"]), 0.025, places=12)
        self.assertAlmostEqual(float(config["search_duration"]), 12.5, places=12)
        self.assertAlmostEqual(
            1.875*float(config["extra_search_distance"])/float(config["search_duration"]),
            0.00375, places=12)

    def test_stage1234_uses_final_matlab_transport_admittance_parameters(self):
        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(package_root, "config", "grasp.yaml"), "r") as stream:
            config = yaml.safe_load(stream)["grasp_control"]
        self.assertAlmostEqual(config["admittance"]["force_rate_gain"], 1.5)
        self.assertAlmostEqual(config["admittance"]["delta_velocity_max"], 0.00045)
        self.assertAlmostEqual(config["admittance"]["settling_hold_duration"], 0.0)
        self.assertEqual(config["adaptive"]["update_decimation"], 5)
        self.assertAlmostEqual(config["adaptive"]["natural_frequency"], 10.0)
        self.assertAlmostEqual(config["adaptive"]["initial_environment_mass"], 0.5)
        self.assertAlmostEqual(config["adaptive"]["environment_mass_min"], 0.0)
        self.assertAlmostEqual(config["adaptive"]["environment_mass_max"], 10.0)
        self.assertAlmostEqual(
            config["adaptive"]["identification_acceleration_cutoff_hz"], 3.0)
        self.assertNotIn("force_contact_recovery_time", config)
        self.assertNotIn("search_completion_position_tolerance", config)

    def test_real_hardware_profile_is_bounded_and_preserves_matlab_base(self):
        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(package_root, "config", "grasp.yaml"), "r") as stream:
            base = yaml.safe_load(stream)["grasp_control"]
        with open(os.path.join(
                package_root, "config", "grasp_real_hardware_override.yaml"), "r") as stream:
            config = yaml.safe_load(stream)["grasp_control"]
        self.assertAlmostEqual(config["force_ramp_duration"], 6.0)
        self.assertAlmostEqual(config["contact_confirm_time"], 0.012)
        self.assertAlmostEqual(config["force_contact_recovery_time"], 0.50)
        self.assertAlmostEqual(config["search_completion_position_tolerance"], 0.001)
        self.assertAlmostEqual(
            config["execution_timing"]["contact_approach_velocity_scale_max"],
            0.10)
        self.assertAlmostEqual(config["admittance"]["force_rate_gain"], 0.5)
        self.assertAlmostEqual(config["admittance"]["force_rate_cutoff_hz"], 1.0)
        self.assertAlmostEqual(config["admittance"]["delta_velocity_max"], 0.00045)
        self.assertAlmostEqual(config["admittance"]["settling_force_band"], 0.5)
        self.assertAlmostEqual(
            config["admittance"]["settling_force_band"],
            base["force_tolerance"])
        # The 06:10 trace measured about 2574 N/m and saturated at 15 N with
        # 5.5 mm.  Hardware needs about 9.4 mm for 25 N and receives a bounded
        # 12 mm allowance; the MATLAB/MuJoCo base remains exactly 5 mm.
        self.assertAlmostEqual(config["admittance"]["delta_max"], 0.012)
        self.assertAlmostEqual(config["admittance"]["settling_velocity_gain"], 1.5e-4)
        # A one-second freeze generated the measured 1.001 Hz relay cycle.
        # Real hardware must converge continuously inside the settling band.
        self.assertAlmostEqual(config["admittance"]["settling_hold_duration"], 0.0)
        self.assertEqual(config["adaptive"]["update_decimation"], 25)
        self.assertAlmostEqual(config["adaptive"]["damping_ratio"], 2.0)
        self.assertAlmostEqual(config["adaptive"]["parameter_filter_gain"], 0.01)

        with open(os.path.join(
                package_root, "config", "grasp_real_hardware_override.yaml"), "r") as stream:
            runtime = yaml.safe_load(stream)
        self.assertIn("closed_chain_transport", runtime)
        self.assertEqual(set(runtime), {"grasp_control", "closed_chain_transport"})
        transport = runtime["closed_chain_transport"]
        self.assertEqual(transport["plant_period"], 0.004)
        self.assertEqual(transport["relative_natural_frequency"][:3], [2, 2, 2])
        self.assertEqual(transport["absolute_natural_frequency"][:3],
                         [1.5, 1.5, 1.5])
        self.assertEqual(transport["jdot_filter_cutoff_hz"], 2.0)
        self.assertEqual(transport["relative_acceleration_filter_cutoff_hz"], 2.0)
        self.assertNotIn("activation_ramp_duration", transport)
        self.assertEqual(set(config), {
            "contact_confirm_time", "force_ramp_duration",
            "force_contact_recovery_time", "search_completion_position_tolerance",
            "execution_timing", "admittance", "adaptive"})
        self.assertEqual(set(config["execution_timing"]), {
            "contact_approach_velocity_scale_max"})
        self.assertEqual(set(config["admittance"]), {
            "force_rate_gain", "force_rate_cutoff_hz", "delta_max",
            "delta_velocity_max",
            "settling_force_band", "settling_velocity_gain",
            "settling_hold_duration"})
        self.assertEqual(set(config["adaptive"]), {
            "update_decimation", "damping_ratio", "parameter_filter_gain"})

    def test_transport_identification_defaults_to_matlab_freeze(self):
        self.assertTrue(adaptive_identification_enabled(True, 5, False))
        self.assertTrue(adaptive_identification_enabled(True, 6, False))
        self.assertFalse(adaptive_identification_enabled(True, 7, False))
        self.assertFalse(adaptive_identification_enabled(False, 7, True))

    def test_transport_identification_can_be_explicitly_enabled(self):
        self.assertTrue(adaptive_identification_enabled(True, 7, True))

    def test_real_stage1234_propagates_transport_identification_option(self):
        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        src_root = os.path.abspath(os.path.join(package_root, ".."))
        expected = "adaptive_update_during_transport"
        paths = [
            os.path.join(package_root, "launch", "grasp.launch"),
            os.path.join(src_root, "dual_elfin03_bringup", "launch",
                         "real_adaptive_grasp_control.launch"),
            os.path.join(src_root, "dual_elfin03_bringup", "launch",
                         "real_grasp_transport_control.launch"),
            os.path.join(src_root, "dual_elfin03_bringup", "launch",
                         "real_stage1234.launch"),
        ]
        for path in paths:
            root = ET.parse(path).getroot()
            self.assertIn(expected, [arg.get("name") for arg in root.findall("arg")], path)

    def test_real_travel_reserve_does_not_fault_at_recorded_october_trace_point(self):
        """The measured 4.950 mm point must remain below the real fault line."""
        p = {"control_period": .004, "tare_duration": .30,
             "hard_force_limit": 40.0, "both_contact_settle_time": .15,
             "force_ramp_duration": 6.0, "hold_force": 25.0,
             "force_tolerance": .5, "force_balance_tolerance": 2.0,
             "delta_velocity_tolerance": .0002,
             "absolute_pose_tolerance": .003,
             "relative_pose_tolerance": .005,
             "grasp_confirm_time": 2.0, "delta_max": .0055}
        supervisor = GraspSupervisor(p)
        supervisor.state = GraspSupervisor.ADMITTANCE
        status = supervisor.step(
            enabled=True, left_contact=True, right_contact=True,
            left_force=24.053, right_force=24.137,
            takeover_latched=True, search_finished=False,
            delta=.004950, delta_dot=0.0,
            absolute_error=0.0, relative_error=0.0)
        self.assertEqual(status["state"], GraspSupervisor.ADMITTANCE)
        self.assertEqual(status["fault_reason"], "")

    def test_real_launch_loads_hardware_profile_after_matlab_base_yaml(self):
        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        grasp_launch = ET.parse(os.path.join(
            package_root, "launch", "grasp.launch")).getroot()
        override_loads = [item for item in grasp_launch.findall("rosparam")
                          if item.get("if") == "$(arg load_runtime_override)"]
        self.assertEqual(len(override_loads), 1)
        loads = list(grasp_launch.findall("rosparam"))
        self.assertGreater(loads.index(override_loads[0]), max(
            index for index, item in enumerate(loads)
            if item.get("file") in (
                "$(arg config_file)", "$(arg transport_config_file)",
                "$(arg hybrid_config_file)")))
        bringup_launch = os.path.abspath(os.path.join(
            package_root, "..", "dual_elfin03_bringup", "launch",
            "real_adaptive_grasp_control.launch"))
        real_root = ET.parse(bringup_launch).getroot()
        enabled = [item for include in real_root.findall("include")
                   for item in include.findall("arg")
                   if item.get("name") == "load_runtime_override"]
        self.assertEqual([item.get("value") for item in enabled], ["true"])

    def test_real_streaming_reference_retime_scales_time_velocity_acceleration(self):
        time = np.array([0.0, 0.01, 0.02])
        q = np.tile(np.arange(12, dtype=float), (3, 1))
        dq = np.ones((3, 12))*2.0
        ddq = np.ones((3, 12))*3.0
        scaled = retime_reference((time, q, dq, ddq), 0.1, "stage1")
        self.assertEqual(scaled[0].size, 21)
        self.assertAlmostEqual(scaled[0][-1], 0.2)
        np.testing.assert_allclose(np.diff(scaled[0]), 0.01)
        np.testing.assert_allclose(scaled[1][0], q[0])
        np.testing.assert_allclose(scaled[1][-1], q[-1])
        np.testing.assert_allclose(scaled[2], np.ones((21, 12))*0.2)
        np.testing.assert_allclose(scaled[3], np.ones((21, 12))*0.03)

    def test_real_streaming_reference_retime_rejects_invalid_scale(self):
        reference = (np.array([0.0, 0.01]), np.zeros((2, 12)),
                     np.zeros((2, 12)), np.zeros((2, 12)))
        with self.assertRaises(ValueError):
            retime_reference(reference, 0.0, "stage1")

    def test_real_streaming_uses_minimum_stage12_style_velocity_stretch(self):
        reference = (np.array([0.0, 0.01]), np.zeros((2, 12)),
                     np.ones((2, 12))*0.5, np.ones((2, 12)))
        scaled, factor = retime_reference_to_velocity_limits(
            reference, np.ones(12), 0.1, "stage1")
        self.assertAlmostEqual(factor, 5.0)
        self.assertAlmostEqual(scaled[0][-1], 0.05)
        np.testing.assert_allclose(scaled[2], 0.1)

    def test_real_contact_approach_scale_is_independent_of_faster_stage1(self):
        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(package_root, "config", "grasp.yaml"), "r") as stream:
            base = yaml.safe_load(stream)["grasp_control"]
        with open(os.path.join(
                package_root, "config", "grasp_real_hardware_override.yaml"), "r") as stream:
            override = yaml.safe_load(stream)["grasp_control"]
        self.assertAlmostEqual(
            base["execution_timing"]["contact_approach_velocity_scale_max"], 1.0)
        requested_scale = 0.5
        stage2_scale = min(
            requested_scale,
            override["execution_timing"]["contact_approach_velocity_scale_max"])
        self.assertAlmostEqual(stage2_scale, 0.1)

    def test_quintic_boundaries(self):
        self.assertEqual(quintic_scaling(0, 2), (0.0, 0.0))
        self.assertEqual(quintic_scaling(2, 2), (1.0, 0.0))

    def test_supervisor_sequence(self):
        p = {"control_period": .01, "tare_duration": .02,
             "hard_force_limit": 40, "both_contact_settle_time": .02,
             "force_ramp_duration": .02, "hold_force": 5,
             "force_tolerance": .1, "force_balance_tolerance": 1,
             "delta_velocity_tolerance": .1, "absolute_pose_tolerance": .1,
             "relative_pose_tolerance": .1, "grasp_confirm_time": .02,
             "delta_max": .01}
        s = GraspSupervisor(p)
        common = dict(enabled=True, takeover_latched=True, search_finished=False,
                      delta=0, delta_dot=0, absolute_error=0, relative_error=0)
        s.step(left_contact=False, right_contact=False, left_force=0, right_force=0, **common)
        self.assertEqual(s.step(left_contact=False, right_contact=False,
                               left_force=0, right_force=0, **common)["state"], 1)
        self.assertEqual(s.step(left_contact=True, right_contact=True,
                               left_force=1, right_force=1, **common)["state"], 4)

    def test_state7_does_not_reapply_force_stability_gate(self):
        p = {"control_period": .01, "tare_duration": .02,
             "hard_force_limit": 40, "both_contact_settle_time": .02,
             "force_ramp_duration": .02, "hold_force": 25,
             "force_tolerance": .5, "force_balance_tolerance": 2,
             "delta_velocity_tolerance": .001,
             "absolute_pose_tolerance": .003,
             "relative_pose_tolerance": .005,
             "grasp_confirm_time": 2.0, "delta_max": .005}
        supervisor = GraspSupervisor(p)
        supervisor.state = GraspSupervisor.COMPLETE
        status = supervisor.step(
            enabled=True, left_contact=True, right_contact=True,
            left_force=20.0, right_force=20.0,
            takeover_latched=True, search_finished=False,
            delta=.003, delta_dot=.0005,
            absolute_error=.1, relative_error=.1)
        self.assertEqual(status["state"], GraspSupervisor.COMPLETE)
        self.assertFalse(status["fault"])

    def test_reference_balance_preserves_total_closure(self):
        p = {"control_period": .004, "extra_search_distance": .005,
             "search_velocity_max": .00375, "force_balance_deadband": .2,
             "force_balance_gain": 2e-5, "balance_velocity_max": 1e-4,
             "balance_max": .001}
        left = np.eye(4); right = np.eye(4)
        g = GraspReferenceGenerator(p, left, right)
        g.step(True, True, 1, 0, False, left, right, 0, 0, 0)
        a, b, _, _, _ = g.step(True, False, 5, 4, True, left, right, .004, 0, 5)
        self.assertAlmostEqual(a[2, 3] + b[2, 3], .004)

    def test_contacted_side_has_zero_takeover_search_distance(self):
        p = {"control_period": .004, "extra_search_distance": .005,
             "search_velocity_max": .00375, "force_balance_deadband": .2,
             "force_balance_gain": 2e-5, "balance_velocity_max": 1e-4,
             "balance_max": .001}
        left = np.eye(4); right = np.eye(4)
        left_nominal = left.copy(); right_nominal = right.copy()
        left_nominal[2, 3] = .020; right_nominal[2, 3] = .010
        generator = GraspReferenceGenerator(p, left_nominal, right_nominal)
        left_desired, _, left_velocity, _, _ = generator.step(
            True, True, GraspSupervisor.LEFT_CONTACT, GraspSupervisor.SEARCH_BOTH,
            False, left, right, 0, 0, 0)
        self.assertEqual(generator.left_distance, 0.0)
        self.assertAlmostEqual(generator.right_distance, .015)
        np.testing.assert_allclose(left_desired, left)
        np.testing.assert_allclose(left_velocity, 0.0)

    def test_search_does_not_finish_until_uncontacted_arm_reaches_endpoint(self):
        p = {"control_period": .01, "extra_search_distance": .025,
             "search_velocity_max": .00375,
             "search_completion_position_tolerance": .001,
             "force_balance_deadband": .2, "force_balance_gain": 2e-5,
             "balance_velocity_max": 1e-4, "balance_max": .001}
        left = np.eye(4); right = np.eye(4)
        generator = GraspReferenceGenerator(p, left, right)
        generator.step(True, True, GraspSupervisor.RIGHT_CONTACT,
                       GraspSupervisor.SEARCH_BOTH, False,
                       left, right, 0, 0, 0)
        generator.search_time = generator.search_duration
        _, _, _, _, finished = generator.step(
            True, False, GraspSupervisor.RIGHT_CONTACT,
            GraspSupervisor.RIGHT_CONTACT, False,
            left, right, 0, 0, 0)
        self.assertFalse(finished)
        left_at_endpoint = left.copy()
        left_at_endpoint[2, 3] = generator.left_distance
        _, _, _, _, finished = generator.step(
            True, False, GraspSupervisor.RIGHT_CONTACT,
            GraspSupervisor.RIGHT_CONTACT, False,
            left_at_endpoint, right, 0, 0, 0)
        self.assertTrue(finished)

    def test_force_ramp_tolerates_short_contact_rebound_then_recovers(self):
        p = {"control_period": .01, "tare_duration": .02,
             "hard_force_limit": 40, "both_contact_settle_time": .02,
             "force_contact_recovery_time": .05,
             "force_ramp_duration": 3.0, "hold_force": 25,
             "force_tolerance": .1, "force_balance_tolerance": 2,
             "delta_velocity_tolerance": .1, "absolute_pose_tolerance": .1,
             "relative_pose_tolerance": .1, "grasp_confirm_time": 2.0,
             "delta_max": .01}
        supervisor = GraspSupervisor(p)
        supervisor.state = GraspSupervisor.FORCE_RAMP
        common = dict(enabled=True, takeover_latched=True,
                      search_finished=False, delta=0, delta_dot=0,
                      absolute_error=0, relative_error=0)
        for _ in range(4):
            result = supervisor.step(
                left_contact=False, right_contact=True,
                left_force=.2, right_force=1.2, **common)
            self.assertEqual(result["state"], GraspSupervisor.FORCE_RAMP)
        result = supervisor.step(
            left_contact=True, right_contact=True,
            left_force=1.1, right_force=1.2, **common)
        self.assertEqual(result["state"], GraspSupervisor.FORCE_RAMP)

    def test_force_ramp_faults_after_contact_recovery_window_expires(self):
        p = {"control_period": .01, "tare_duration": .02,
             "hard_force_limit": 40, "both_contact_settle_time": .02,
             "force_contact_recovery_time": .03,
             "force_ramp_duration": 3.0, "hold_force": 25,
             "force_tolerance": .1, "force_balance_tolerance": 2,
             "delta_velocity_tolerance": .1, "absolute_pose_tolerance": .1,
             "relative_pose_tolerance": .1, "grasp_confirm_time": 2.0,
             "delta_max": .01}
        supervisor = GraspSupervisor(p)
        supervisor.state = GraspSupervisor.FORCE_RAMP
        common = dict(enabled=True, takeover_latched=True,
                      search_finished=False, delta=0, delta_dot=0,
                      absolute_error=0, relative_error=0,
                      left_contact=False, right_contact=True,
                      left_force=.2, right_force=1.2)
        supervisor.step(**common)
        supervisor.step(**common)
        result = supervisor.step(**common)
        self.assertEqual(result["state"], GraspSupervisor.FAULT)
        self.assertEqual(result["fault_reason"],
                         "contact_lost_during_force_ramp")

    def test_external_tare_ready_gates_state_zero(self):
        p = {"control_period": .01, "tare_duration": .02,
             "hard_force_limit": 40, "both_contact_settle_time": .02,
             "force_ramp_duration": .02, "hold_force": 5,
             "force_tolerance": .1, "force_balance_tolerance": 1,
             "delta_velocity_tolerance": .1, "absolute_pose_tolerance": .1,
             "relative_pose_tolerance": .1, "grasp_confirm_time": .02,
             "delta_max": .01}
        supervisor = GraspSupervisor(p)
        arguments = dict(
            enabled=True, left_contact=False, right_contact=False,
            left_force=0.0, right_force=0.0, takeover_latched=False,
            search_finished=False, delta=0.0, delta_dot=0.0,
            absolute_error=0.0, relative_error=0.0)
        for _ in range(10):
            result = supervisor.step(tare_ready=False, **arguments)
        self.assertEqual(result["state"], GraspSupervisor.TARE)
        result = supervisor.step(tare_ready=True, **arguments)
        self.assertEqual(result["state"], GraspSupervisor.SEARCH_BOTH)


if __name__ == "__main__":
    unittest.main()
