from __future__ import absolute_import, division, print_function

import os
import unittest
import xml.etree.ElementTree as ET


class MujocoContractTest(unittest.TestCase):
    def setUp(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        self.model_path = os.path.join(
            root, "dual_elfin03_description", "mujoco",
            "dual_arm_elfin3_torque_grasp.xml")
        self.root = ET.parse(self.model_path).getroot()
        self.package_root = os.path.join(root, "dual_elfin03_mujoco")

    def test_joint_and_actuator_order(self):
        expected = (["l_elfin_joint{}".format(i) for i in range(1, 7)]
                    + ["r_elfin_joint{}".format(i) for i in range(1, 7)])
        joints = [item.get("name") for item in self.root.findall(".//joint")
                  if item.get("type") == "hinge"]
        motors = self.root.findall("./actuator/motor")
        self.assertEqual(joints, expected)
        self.assertEqual([item.get("joint") for item in motors], expected)

    def test_base_mounts_match_the_planning_urdf(self):
        left = self.root.find("./worldbody/body[@name='l_elfin_base_link']")
        right = self.root.find("./worldbody/body[@name='r_elfin_base_link']")
        self.assertEqual(
            [float(value) for value in left.get("pos").split()],
            [-0.7, 0.0, 0.0])
        self.assertEqual(
            [float(value) for value in right.get("pos").split()],
            [0.7, 0.0, 0.0])

    def test_original_timestep_and_effort_limits(self):
        self.assertEqual(float(self.root.find("option").get("timestep")), 0.001)
        ranges = [item.get("ctrlrange") for item in
                  self.root.findall("./actuator/motor")]
        self.assertEqual(ranges[:6], ["-104 104", "-104 104", "-69 69",
                                     "-69 69", "-34 34", "-34 34"])
        self.assertEqual(ranges[6:], ranges[:6])

    def test_plant_is_frozen_until_first_controller_command(self):
        launch = ET.parse(os.path.join(
            self.package_root, "launch", "mujoco_bridge.launch")).getroot()
        values = {item.get("name"): item.get("value")
                  for item in launch.findall(".//param")}
        self.assertEqual(values.get("wait_for_first_command"), "true")
        with open(os.path.join(
                self.package_root, "scripts", "dual_elfin03_mujoco_bridge.py"),
                "r") as stream:
            source = stream.read()
        self.assertIn("not self._has_received_command()", source)
        frozen_branch = source.split(
            "not self._has_received_command():", 1)[1].split(
                "self.data.ctrl[self.actuator_ids]", 1)[0]
        self.assertNotIn("mujoco.mj_step", frozen_branch)

    def test_automatic_goal_waits_for_controller_torque(self):
        with open(os.path.join(
                self.package_root, "scripts", "run_single_world_target_test.py"),
                "r") as stream:
            source = stream.read()
        joint_wait = source.index(
            'wait_for_message("/joint_states", JointState')
        torque_wait = source.index(
            "wait_for_message(torque_topic, Float64MultiArray")
        send_goal = source.index("client.send_goal")
        self.assertLess(joint_wait, torque_wait)
        self.assertLess(torque_wait, send_goal)


if __name__ == "__main__":
    unittest.main()
