from __future__ import absolute_import, division, print_function

import hashlib
import os
import unittest
import xml.etree.ElementTree as ET


class ConfirmedDualUrdfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        cls.path = os.path.join(package_root, "urdf", "dual_arm_elfin3.urdf")
        with open(cls.path, "rb") as stream:
            cls.raw = stream.read()
        cls.root = ET.fromstring(cls.raw)

    def test_relocated_file_is_exact_confirmed_revision(self):
        self.assertEqual(
            hashlib.sha256(self.raw).hexdigest().upper(),
            "56238E8E61D0F052BE78A4E73E04EB8EE1EEAD951EE423B3DF00D053D1E13239",
        )

    def test_dual_elfin03_joint_contract(self):
        self.assertEqual(self.root.attrib["name"], "dual_arm_elfin3_world")
        self.assertEqual(len(self.root.findall("link")), 25)
        self.assertEqual(len(self.root.findall("joint")), 24)
        active = [
            joint for joint in self.root.findall("joint")
            if joint.attrib.get("type") != "fixed"
        ]
        expected = ["l_elfin_joint{}".format(i) for i in range(1, 7)]
        expected += ["r_elfin_joint{}".format(i) for i in range(1, 7)]
        self.assertEqual([joint.attrib["name"] for joint in active], expected)
        link_names = {link.attrib["name"] for link in self.root.findall("link")}
        self.assertTrue({"gripper_tcp_l", "gripper_tcp_r", "l_ft_body", "r_ft_body"}.issubset(link_names))

    def test_world_mounts_match_confirmed_physical_left_right_layout(self):
        expected = {
            "world_to_l_elfin_base_link": [-0.7, 0.0, 0.0],
            "world_to_r_elfin_base_link": [0.7, 0.0, 0.0],
        }
        joints = {joint.attrib["name"]: joint for joint in self.root.findall("joint")}
        for name, xyz in expected.items():
            origin = joints[name].find("origin")
            self.assertEqual(
                [float(value) for value in origin.attrib["xyz"].split()], xyz)
            self.assertEqual(
                [float(value) for value in origin.attrib["rpy"].split()],
                [0.0, 0.0, 0.0])

    def test_all_meshes_resolve_from_new_description_package(self):
        filenames = [mesh.attrib["filename"] for mesh in self.root.findall(".//mesh")]
        self.assertEqual(len(filenames), 28)
        self.assertTrue(all(
            value.startswith("package://dual_elfin03_description/")
            for value in filenames
        ))


if __name__ == "__main__":
    unittest.main()
