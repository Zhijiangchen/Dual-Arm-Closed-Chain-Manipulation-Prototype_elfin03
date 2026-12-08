from __future__ import absolute_import, division, print_function

import io
import os
import unittest
import xml.etree.ElementTree as ET

import yaml


class MatlabRosConsistencyContractTest(unittest.TestCase):
    """Lock the shared method and isolate documented hardware adaptations."""

    def setUp(self):
        self.package = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.src = os.path.abspath(os.path.join(self.package, ".."))
        workspace = os.path.abspath(os.path.join(self.src, ".."))
        desktop = os.path.dirname(workspace)
        self.matlab_root = os.environ.get(
            "DUAL_ARM_MATLAB_ROOT",
            os.path.join(desktop, "dual_arm_research", "matlab_simulation",
                         "dual_arm_e03"))

    def _yaml(self, package, relative_path):
        path = os.path.join(self.src, package, relative_path)
        with io.open(path, "r", encoding="utf-8") as stream:
            return yaml.safe_load(stream)

    @staticmethod
    def _fixed_origin(path, joint_name):
        root = ET.parse(path).getroot()
        for joint in root.findall("joint"):
            if joint.get("name") == joint_name:
                origin = joint.find("origin")
                return [float(value) for value in origin.get("xyz").split()]
        raise AssertionError("joint not found: {} in {}".format(joint_name, path))

    def test_ros_urdf_and_mujoco_use_the_same_physical_base_frames(self):
        urdf = os.path.join(self.src, "dual_elfin03_description", "urdf",
                            "dual_arm_elfin3.urdf")
        self.assertEqual(
            self._fixed_origin(urdf, "world_to_l_elfin_base_link"),
            [-0.7, 0.0, 0.0])
        self.assertEqual(
            self._fixed_origin(urdf, "world_to_r_elfin_base_link"),
            [0.7, 0.0, 0.0])

        xml_path = os.path.join(self.src, "dual_elfin03_description", "mujoco",
                                "dual_arm_elfin3_torque_grasp.xml")
        bodies = {body.get("name"): body for body in ET.parse(xml_path).getroot().iter("body")}
        self.assertEqual(
            [float(value) for value in bodies["l_elfin_base_link"].get("pos").split()],
            [-0.7, 0.0, 0.0])
        self.assertEqual(
            [float(value) for value in bodies["r_elfin_base_link"].get("pos").split()],
            [0.7, 0.0, 0.0])

    def test_shared_matlab_method_parameters_remain_in_base_profiles(self):
        grasp = self._yaml(
            "dual_elfin03_grasp", "config/grasp.yaml")["grasp_control"]
        transport = self._yaml(
            "dual_elfin03_closed_chain_transport",
            "config/closed_chain_transport.yaml")["closed_chain_transport"]
        stage2 = self._yaml(
            "pregrasp_grasp", "config/pregrasp_grasp.yaml")["planning"]
        trajectory = self._yaml(
            "dual_elfin03_trajectory_control",
            "config/trajectory_control.yaml")["controller"]

        self.assertEqual((stage2["approachDistance"], stage2["approachDuration"]),
                         (0.060, 2.0))
        self.assertEqual((grasp["control_period"], grasp["plant_period"]),
                         (0.004, 0.001))
        self.assertEqual(
            (grasp["touch_force_on"], grasp["touch_force_off"],
             grasp["contact_confirm_time"], grasp["contact_lost_time"],
             grasp["both_contact_settle_time"]),
            (1.0, 0.5, 0.05, 0.10, 0.15))
        self.assertEqual(grasp["hold_force"], 25.0)
        # User-selected final experimental tolerance; MATLAB remains unchanged.
        self.assertEqual(grasp["force_tolerance"], 0.5)
        self.assertEqual((grasp["extra_search_distance"], grasp["search_duration"]),
                         (0.025, 12.5))
        self.assertEqual(grasp["admittance"]["mass_initial"], 2.0)
        self.assertEqual(grasp["admittance"]["damping_initial"], 1200.0)
        self.assertEqual(grasp["admittance"]["force_rate_gain"], 1.5)
        self.assertEqual(grasp["admittance"]["delta_max"], 0.005)
        self.assertEqual(grasp["admittance"]["delta_velocity_max"], 0.00045)
        self.assertEqual(
            (grasp["admittance"]["delta_velocity_tolerance"],
             grasp["admittance"]["force_balance_gain"],
             grasp["admittance"]["force_balance_deadband"],
             grasp["admittance"]["balance_velocity_max"],
             grasp["admittance"]["balance_max"]),
            (2.0e-4, 2.0e-5, 0.2, 1.0e-4, 1.0e-3))
        self.assertEqual(
            grasp["task_control"]["absolute_feedback_diagonal"],
            [3, 3, 3, 2, 2, 2])
        self.assertEqual(
            grasp["task_control"]["relative_feedback_diagonal"],
            [4, 4, 4, 3, 3, 3])
        self.assertEqual(
            (grasp["task_control"]["damping_absolute"],
             grasp["task_control"]["damping_relative"],
             grasp["task_control"]["null_space_gain"]),
            (0.03, 0.03, 0.0))
        self.assertEqual(
            (grasp["absolute_pose_tolerance"],
             grasp["relative_pose_tolerance"],
             grasp["grasp_confirm_time"],
             grasp["acceleration_filter_cutoff_hz"]),
            (0.003, 0.005, 2.0, 15.0))
        self.assertTrue(grasp["adaptive"]["enabled"])
        self.assertFalse(grasp["adaptive"]["update_during_transport"])
        self.assertEqual(grasp["adaptive"]["update_decimation"], 5)
        self.assertEqual(grasp["adaptive"]["natural_frequency"], 10.0)
        self.assertEqual(grasp["adaptive"]["damping_ratio"], 1.2)
        self.assertEqual(trajectory["wn"],
                         [20.0, 20.0, 20.5, 22.8, 22.2, 22.2] * 2)
        self.assertEqual(trajectory["zeta"], [1.1] * 12)
        self.assertEqual(transport["requested_segment_times"], [8.0, 4.0, 8.0, 4.0])
        self.assertFalse(transport["loop"])
        self.assertEqual(
            transport["delta_position_columns"],
            [[0.0, 0.0, 0.0, 0.0],
             [0.0, -0.2, 0.0, 0.2],
             [0.3, 0.0, -0.3, 0.0]])
        self.assertEqual(
            (transport["max_cartesian_speed"],
             transport["max_cartesian_acceleration"]),
            (0.0234375, 0.018))
        self.assertEqual(transport["relative_natural_frequency"],
                         [10, 10, 10, 1, 1, 1])
        self.assertEqual(transport["absolute_natural_frequency"],
                         [6, 6, 6, 1, 1, 1])
        self.assertEqual(transport["activation_ramp_duration"], 0.0)

    def test_real_profile_is_an_explicit_bounded_allowlist(self):
        runtime = self._yaml(
            "dual_elfin03_grasp",
            "config/grasp_real_hardware_override.yaml")["grasp_control"]
        self.assertEqual(set(runtime), {
            "contact_confirm_time", "force_ramp_duration",
            "force_contact_recovery_time", "search_completion_position_tolerance",
            "execution_timing", "admittance", "adaptive"})
        self.assertEqual(set(runtime["execution_timing"]), {
            "contact_approach_velocity_scale_max"})
        self.assertEqual(set(runtime["admittance"]), {
            "force_rate_gain", "force_rate_cutoff_hz", "delta_max",
            "delta_velocity_max", "settling_force_band",
            "settling_velocity_gain", "settling_hold_duration"})
        self.assertEqual(set(runtime["adaptive"]), {
            "update_decimation", "damping_ratio", "parameter_filter_gain"})
        self.assertEqual(
            (runtime["contact_confirm_time"], runtime["force_ramp_duration"],
             runtime["force_contact_recovery_time"],
             runtime["search_completion_position_tolerance"]),
            (0.012, 6.0, 0.50, 0.001))
        self.assertEqual(
            runtime["execution_timing"]["contact_approach_velocity_scale_max"],
            0.10)
        self.assertEqual(
            (runtime["admittance"]["force_rate_gain"],
             runtime["admittance"]["force_rate_cutoff_hz"],
             runtime["admittance"]["delta_max"],
             runtime["admittance"]["delta_velocity_max"],
             runtime["admittance"]["settling_force_band"],
             runtime["admittance"]["settling_velocity_gain"],
             runtime["admittance"]["settling_hold_duration"]),
            (0.5, 1.0, 0.012, 0.00045, 0.5, 1.5e-4, 0.0))
        self.assertEqual(
            (runtime["adaptive"]["update_decimation"],
             runtime["adaptive"]["damping_ratio"],
             runtime["adaptive"]["parameter_filter_gain"]),
            (25, 2.0, 0.01))
        whole_runtime = self._yaml(
            "dual_elfin03_grasp", "config/grasp_real_hardware_override.yaml")
        transport_runtime = whole_runtime["closed_chain_transport"]
        self.assertEqual(set(transport_runtime), {
            "plant_period", "relative_natural_frequency",
            "absolute_natural_frequency", "jdot_filter_cutoff_hz",
            "relative_acceleration_filter_cutoff_hz"})
        self.assertEqual(transport_runtime["plant_period"], 0.004)
        self.assertEqual(transport_runtime["relative_natural_frequency"],
                         [2, 2, 2, 1, 1, 1])
        self.assertEqual(transport_runtime["absolute_natural_frequency"],
                         [1.5, 1.5, 1.5, 1, 1, 1])
        self.assertEqual(transport_runtime["jdot_filter_cutoff_hz"], 2.0)
        self.assertEqual(
            transport_runtime["relative_acceleration_filter_cutoff_hz"], 2.0)
        self.assertNotIn("activation_ramp_duration", transport_runtime)


if __name__ == "__main__":
    unittest.main()
