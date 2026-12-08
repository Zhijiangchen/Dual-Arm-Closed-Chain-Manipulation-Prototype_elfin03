from __future__ import absolute_import, division, print_function

import os
import io
import unittest
import xml.etree.ElementTree as ET

import yaml


class EndToEndFrequencyContractTest(unittest.TestCase):
    """Prevent silent drift in the deliberately multi-rate ROS pipeline."""

    def setUp(self):
        self.bringup = os.path.abspath(os.path.join(
            os.path.dirname(__file__), ".."))
        self.src = os.path.abspath(os.path.join(self.bringup, ".."))

    def _yaml(self, package, relative_path):
        path = os.path.join(self.src, package, relative_path)
        with io.open(path, "r", encoding="utf-8") as stream:
            return yaml.safe_load(stream)

    def test_planner_is_timestamp_interpolated_not_sample_counted(self):
        planner = self._yaml(
            "dual_elfin03_planner", "config/dual_arm_efin3_config.yaml")
        self.assertAlmostEqual(float(planner["controlPeriod"]), 0.010)
        controller_path = os.path.join(
            self.src, "dual_elfin03_grasp", "scripts",
            "dual_elfin03_grasp_controller.py")
        with open(controller_path, "r") as stream:
            source = stream.read()
        self.assertIn("interpolate_reference(", source)
        self.assertIn("elapsed_wall", source)

    def test_mujoco_plant_feedback_and_control_have_integer_ratios(self):
        xml_path = os.path.join(
            self.src, "dual_elfin03_description", "mujoco",
            "dual_arm_elfin3_torque_grasp.xml")
        plant_period = float(ET.parse(xml_path).getroot().find(
            "option").get("timestep"))
        controller = self._yaml(
            "dual_elfin03_trajectory_control",
            "config/trajectory_control.yaml")["controller"]
        grasp = self._yaml(
            "dual_elfin03_grasp", "config/grasp.yaml")["grasp_control"]
        control_period = float(controller["control_period"])
        self.assertAlmostEqual(control_period, float(grasp["control_period"]))
        self.assertAlmostEqual(control_period / plant_period, 4.0)
        bridge = ET.parse(os.path.join(
            self.src, "dual_elfin03_mujoco", "launch",
            "mujoco_bridge.launch")).getroot()
        feedback = [item for node in bridge.findall("node")
                    for item in node.findall("param")
                    if item.get("name") == "feedback_period"]
        self.assertEqual(len(feedback), 1)
        self.assertAlmostEqual(float(feedback[0].get("value")), control_period)

    def test_real_sensor_control_and_tcp_ratios_are_explicit_and_safe(self):
        sensor = self._yaml(
            "dual_elfin03_adaptive_compliance",
            "config/adaptive_compliance.yaml")["force_sensor"]
        grasp = self._yaml(
            "dual_elfin03_grasp", "config/grasp.yaml")["grasp_control"]
        driver = self._yaml(
            "hansrobot_tcp_driver",
            "config/dual_hansrobot_tcp_driver.yaml")["driver"]
        control_period = float(grasp["control_period"])
        servo_period = float(driver["servo_period"])
        self.assertAlmostEqual(
            1.0 / float(sensor["hps_ft060e"]["update_rate"]),
            control_period)
        ratio = servo_period / control_period
        self.assertAlmostEqual(ratio, round(ratio))
        self.assertEqual(int(round(ratio)), 5)
        self.assertAlmostEqual(float(driver["sdk_servo_time"]), servo_period)
        self.assertLessEqual(float(driver["sdk_lookahead_time"]), servo_period)
        self.assertGreaterEqual(
            float(driver["streaming_reference_timeout"]),
            2.0 * servo_period)
        self.assertGreaterEqual(float(driver["feedback_timeout"]),
                                3.0 * servo_period)
        self.assertGreaterEqual(float(grasp["ros"]["feedback_timeout"]),
                                3.0 * servo_period)
        self.assertGreaterEqual(float(sensor["hps_ft060e"]["stale_timeout"]),
                                3.0 * control_period)
        self.assertLess(float(sensor["hps_ft060e"]["stale_timeout"]),
                        float(sensor["message_timeout"]))

    def test_real_transport_integrates_at_the_position_servo_boundary(self):
        base = self._yaml(
            "dual_elfin03_closed_chain_transport",
            "config/closed_chain_transport.yaml")["closed_chain_transport"]
        runtime = self._yaml(
            "dual_elfin03_grasp",
            "config/grasp_real_hardware_override.yaml")["closed_chain_transport"]
        control_period = float(base["control_period"])
        self.assertAlmostEqual(float(base["plant_period"]), 0.001)
        self.assertAlmostEqual(float(runtime["plant_period"]), control_period)

    def test_real_nodes_have_bounded_cycle_overrun_watchdogs(self):
        grasp = self._yaml(
            "dual_elfin03_grasp", "config/grasp.yaml")["grasp_control"]
        driver = self._yaml(
            "hansrobot_tcp_driver",
            "config/dual_hansrobot_tcp_driver.yaml")["driver"]
        for config in (grasp["timing_watchdog"],
                       driver["timing_watchdog"]):
            self.assertGreaterEqual(float(config["overrun_factor"]), 1.5)
            self.assertGreaterEqual(int(config["maximum_consecutive_overruns"]), 2)

    def test_high_rate_edges_are_latest_value_not_fifo_backlogs(self):
        paths = [
            ("dual_elfin03_adaptive_compliance",
             "scripts/hps_ft060e_processor.py"),
            ("dual_elfin03_grasp",
             "scripts/dual_elfin03_grasp_controller.py"),
            ("hansrobot_tcp_driver",
             "scripts/dual_hansrobot_tcp_driver.py"),
        ]
        for package, relative_path in paths:
            with open(os.path.join(self.src, package, relative_path), "r") as stream:
                source = stream.read()
            self.assertIn("queue_size=1", source, relative_path)
        processor_path = os.path.join(
            self.src, "dual_elfin03_adaptive_compliance", "scripts",
            "hps_ft060e_processor.py")
        with open(processor_path, "r") as stream:
            source = stream.read()
        self.assertIn("LatestSampleMailbox", source)
        self.assertIn("tcp_nodelay=True", source)


if __name__ == "__main__":
    unittest.main()
