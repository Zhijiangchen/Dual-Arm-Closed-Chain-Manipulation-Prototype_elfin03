# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import struct
import os
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from dual_elfin03_adaptive_compliance.hps_ft060e_protocol import (
    FRAME_SIZE, FrameParser, crc16_ccitt, parse_ft_frame)


def _frame(values, status=0):
    payload = bytearray([0xF6, 0x6F, 0x1B, 0x00, status, 0x00])
    for value in values:
        payload.extend(bytearray(struct.pack("<i", int(value))))
    crc = crc16_ccitt(payload[3:30])
    payload.extend(bytearray([crc & 0xFF, (crc >> 8) & 0xFF, 0x6F, 0xF6]))
    return payload


class HPSFT060EProtocolTest(unittest.TestCase):
    def test_crc16_ccitt_reference_vector(self):
        self.assertEqual(crc16_ccitt(bytearray(b"123456789")), 0x29B1)

    def test_extract_partial_noisy_stream_and_parse_little_endian_axes(self):
        expected_raw = [1000, -2000, 3000, -4000, 5000, -6000]
        frame = _frame(expected_raw)
        self.assertEqual(len(frame), FRAME_SIZE)
        parser = FrameParser()
        frames, crc_errors = parser.feed(bytearray([1, 2, 3]) + frame[:12])
        self.assertEqual(frames, [])
        self.assertEqual(crc_errors, 0)
        frames, crc_errors = parser.feed(frame[12:])
        self.assertEqual(crc_errors, 0)
        self.assertEqual(len(frames), 1)
        np.testing.assert_allclose(
            parse_ft_frame(frames[0]),
            [1.0, -2.0, 3.0, -4.0, 5.0, -6.0])

    def test_crc_error_is_counted_and_abnormal_status_is_preserved(self):
        damaged = _frame([0] * 6)
        damaged[8] ^= 0x01
        abnormal = _frame([1000] * 6, status=2)
        parser = FrameParser()
        frames, crc_errors = parser.feed(damaged + abnormal)
        self.assertEqual(crc_errors, 1)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0][4], 2)

    def test_dual_serial_launch_keeps_confirmed_left_right_contract(self):
        package = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        root = ET.parse(os.path.join(
            package, "launch", "hps_ft060e_serial.launch")).getroot()
        defaults = {item.get("name"): item.get("default")
                    for item in root.findall("arg")}
        self.assertEqual(
            defaults["left_port"],
            "$(optenv HPS_FT_LEFT_PORT /dev/hps_ft_left)")
        self.assertEqual(
            defaults["right_port"],
            "$(optenv HPS_FT_RIGHT_PORT /dev/hps_ft_right)")
        nodes = {item.get("name"): item for item in root.findall("node")}
        left = {item.get("name"): item.get("value")
                for item in nodes["left_hps_ft060e_serial_driver"].findall("param")}
        right = {item.get("name"): item.get("value")
                 for item in nodes["right_hps_ft060e_serial_driver"].findall("param")}
        self.assertEqual(left["side"], "left")
        self.assertEqual(right["side"], "right")
        self.assertEqual(left["output_topic"], "$(arg left_output_topic)")
        self.assertEqual(right["output_topic"], "$(arg right_output_topic)")

    def test_serial_driver_reopens_device_after_a_stall(self):
        package = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        path = os.path.join(package, "scripts", "hps_ft060e_serial_driver.py")
        with open(path, "r") as stream:
            source = stream.read()
        self.assertIn("def _open_serial_locked(self):", source)
        self.assertIn("def _close_serial_locked(self):", source)
        recovery = source[source.index("def _recover_stalled_stream"):
                          source.index("def step", source.index(
                              "def _recover_stalled_stream"))]
        self.assertIn("self._close_serial_locked()", recovery)
        self.assertIn("self._open_serial_locked()", recovery)

    def test_hps_compose_supports_usb_hotplug(self):
        package = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        compose = os.path.abspath(os.path.join(
            package, "..", "..", "docker", "docker-compose.hps.yml"))
        with open(compose, "r") as stream:
            source = stream.read()
        self.assertIn("/dev:/host/dev", source)
        self.assertIn("c 188:* rwm", source)
        self.assertIn("HPS_FT_LEFT_PORT: /host/dev/hps_ft_left", source)
        self.assertIn("HPS_FT_RIGHT_PORT: /host/dev/hps_ft_right", source)

    def test_standalone_processing_plot_launch_wires_complete_chain(self):
        package = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        root = ET.parse(os.path.join(
            package, "launch", "hps_ft060e_live_test.launch")).getroot()
        includes = [item.get("file", "") for item in root.findall("include")]
        nodes = {item.get("type"): item for item in root.findall("node")}
        self.assertTrue(any("hps_ft060e_serial.launch" in item for item in includes))
        self.assertTrue(any("adaptive_compliance.launch" in item for item in includes))
        self.assertTrue(any("ft_mode_realtime_plot.launch" in item for item in includes))
        self.assertIn("hps_ft060e_test_coordinator.py", nodes)

    def test_real_hps_contact_direction_converts_negative_fz_to_positive_force(self):
        package = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(package, "config", "adaptive_compliance.yaml"),
                  "r") as stream:
            config = yaml.safe_load(stream)["force_sensor"]
        # MuJoCo retains its established convention; only real HPS is inverted.
        self.assertEqual(config["force_sign_left"], 1.0)
        self.assertEqual(config["force_sign_right"], 1.0)
        self.assertEqual(config["hps_ft060e"]["force_sign_left"], -1.0)
        self.assertEqual(config["hps_ft060e"]["force_sign_right"], -1.0)
        controller = os.path.abspath(os.path.join(
            package, "..", "dual_elfin03_grasp", "scripts",
            "dual_elfin03_grasp_controller.py"))
        with open(controller, "r") as stream:
            source = stream.read()
        self.assertIn('hps_sensor = self.sensor["hps_ft060e"]', source)


if __name__ == "__main__":
    unittest.main()
