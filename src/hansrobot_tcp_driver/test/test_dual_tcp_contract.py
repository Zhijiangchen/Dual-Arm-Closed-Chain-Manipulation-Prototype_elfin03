from __future__ import absolute_import, division, print_function

import os
import unittest
import xml.etree.ElementTree as ET

import yaml


class DualTcpContractTest(unittest.TestCase):
    def test_push_failure_collects_controller_state_diagnostics(self):
        package = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        path = os.path.join(package, "scripts", "dual_hansrobot_tcp_driver.py")
        with open(path, "r") as stream:
            source = stream.read()
        self.assertIn("HRIF_ReadCurFSM", source)
        self.assertIn("HRIF_ReadRobotState", source)
        self.assertIn("HRIF_ReadAxisErrorCode", source)

    def setUp(self):
        self.package_root = os.path.abspath(os.path.join(
            os.path.dirname(__file__), ".."))
        workspace_src = os.path.abspath(os.path.join(
            self.package_root, ".."))
        self.bringup_root = os.path.join(
            workspace_src, "dual_elfin03_bringup")

    def test_yaml_has_two_real_controllers_and_fixed_joint_order(self):
        with open(os.path.join(
                self.package_root, "config",
                "dual_hansrobot_tcp_driver.yaml"), "r") as stream:
            driver = yaml.safe_load(stream)["driver"]
        self.assertEqual(driver["left"]["robot_ip"], "192.168.1.11")
        self.assertEqual(driver["right"]["robot_ip"], "192.168.0.10")
        expected_left = ["l_elfin_joint{}".format(i) for i in range(1, 7)]
        expected_right = ["r_elfin_joint{}".format(i) for i in range(1, 7)]
        self.assertEqual(driver["left"]["joint_names"], expected_left)
        self.assertEqual(driver["right"]["joint_names"], expected_right)
        self.assertEqual(
            driver["planned_trajectory_topic"],
            "/dual_elfin03_controller/command")
        self.assertEqual(
            driver["streaming_reference_topic"],
            "/dual_elfin03_controller/streaming_reference")
        self.assertGreater(float(driver["maximum_following_error"]), 0.0)
        self.assertEqual(
            driver["trajectory_complete_topic"],
            "/dual_elfin03_driver/trajectory_complete")
        self.assertEqual(
            driver["streaming_ready_topic"],
            "/dual_elfin03_driver/streaming_ready")
        self.assertGreater(float(driver["goal_position_tolerance"]), 0.0)
        # A long ServoJ lookahead is a low-pass delay.  For the real force
        # loop it must not exceed one 50 Hz command interval, otherwise the
        # delayed position plant forms a contact-force limit cycle.
        self.assertAlmostEqual(
            float(driver["sdk_servo_time"]),
            float(driver["servo_period"]))
        self.assertAlmostEqual(
            float(driver["sdk_lookahead_time"]),
            float(driver["servo_period"]))

    def test_real_stage1234_wires_streaming_handshake_and_speed_scales(self):
        root = ET.parse(os.path.join(
            self.bringup_root, "launch", "real_stage1234.launch")).getroot()
        control = [item for item in root.findall("include")
                   if "real_grasp_transport_control.launch" in item.get("file")][0]
        arguments = dict((item.get("name"), item.get("value"))
                         for item in control.findall("arg"))
        self.assertEqual(arguments["require_streaming_ready"],
                         "$(arg command_output_enabled)")
        self.assertEqual(arguments["hardware_velocity_scale"],
                         "$(arg velocity_scale)")

    def test_real_launch_uses_tcp_and_not_computed_torque(self):
        root = ET.parse(os.path.join(
            self.bringup_root, "launch",
            "real_tcp_planning_control.launch")).getroot()
        includes = [item.get("file") for item in root.findall("include")]
        self.assertTrue(any("dual_hansrobot_tcp_driver.launch" in value
                            for value in includes))
        self.assertFalse(any("trajectory_control.launch" in value
                             for value in includes))

    def test_mujoco_launch_still_uses_computed_torque(self):
        root = ET.parse(os.path.join(
            self.bringup_root, "launch",
            "mujoco_planning_control.launch")).getroot()
        includes = [item.get("file") for item in root.findall("include")]
        self.assertTrue(any("trajectory_control.launch" in value
                            for value in includes))

    def test_real_stage12_waits_for_physical_completion_feedback(self):
        root = ET.parse(os.path.join(
            self.bringup_root, "launch", "real_stage12.launch")).getroot()
        online = [item for item in root.findall("include")
                  if "online_sequence.launch" in item.get("file")][0]
        arguments = dict((item.get("name"), item.get("value"))
                         for item in online.findall("arg"))
        self.assertEqual(
            arguments["wait_for_execution_complete"],
            "$(arg command_output_enabled)")


if __name__ == "__main__":
    unittest.main()
