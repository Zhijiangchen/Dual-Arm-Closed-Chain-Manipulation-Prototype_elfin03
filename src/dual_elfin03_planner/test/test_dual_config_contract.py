from __future__ import absolute_import, division, print_function

import os
import io
import unittest

import yaml


class DualConfigContractTest(unittest.TestCase):
    def setUp(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with io.open(
            os.path.join(root, "config", "dual_arm_efin3_config.yaml"),
            "r",
            encoding="utf-8",
        ) as stream:
            self.cfg = yaml.safe_load(stream)

    def test_joint_order_and_dimensions(self):
        self.assertEqual(self.cfg["nq"], 12)
        expected = ["l_elfin_joint{}".format(i) for i in range(1, 7)]
        expected += ["r_elfin_joint{}".format(i) for i in range(1, 7)]
        self.assertEqual(self.cfg["jointNames"], expected)
        for field in ("qMin", "qMax", "qdMax", "qHome", "qPlanningStart"):
            self.assertEqual(len(self.cfg[field]), 12)

    def test_dual_frames_and_pinocchio_collision_backend(self):
        self.assertEqual(self.cfg["leftEEName"], "gripper_tcp_l")
        self.assertEqual(self.cfg["rightEEName"], "gripper_tcp_r")
        self.assertEqual(self.cfg["leftBaseName"], "l_elfin_base_link")
        self.assertEqual(self.cfg["rightBaseName"], "r_elfin_base_link")
        self.assertIn(self.cfg["collision"]["backend"], ("pinocchio_hppfcl", "pinocchio_coal"))

    def test_loadefin3robot_runtime_contract(self):
        model = self.cfg["robotModel"]
        self.assertEqual(model["descriptionPackage"], "dual_elfin03_description")
        self.assertEqual(model["urdfRelativePath"], "urdf/dual_arm_elfin3.urdf")
        self.assertTrue(model["useUrdfTcpIfAvailable"])
        self.assertFalse(model["addVirtualGripperIfMissing"])
        self.assertTrue(model["loadCollisionModel"])

    def test_pinocchio_ik_adapter_parameters_are_in_yaml(self):
        ik = self.cfg["ik"]
        self.assertGreater(ik["pinocchioDamping"], 0.0)
        self.assertGreater(ik["pinocchioIntegrationStep"], 0.0)
        self.assertGreater(ik["pinocchioMaximumVelocityNorm"], 0.0)
        self.assertGreaterEqual(ik["pinocchioStagnationTolerance"], 0.0)
        self.assertGreaterEqual(ik["pinocchioStagnationIterations"], 1)

    def test_static_mounting_defaults_match_matlab_table_configuration(self):
        self.assertEqual(self.cfg["mountingMode"], "table")
        self.assertEqual(self.cfg["environment"]["mountingMode"], "table")
        self.assertFalse(self.cfg["collision"]["usePedestal"])
        self.assertEqual(
            self.cfg["collision"]["allowedBaseContactObjects"],
            ["table", "left\\_box", "right\\_post"])


if __name__ == "__main__":
    unittest.main()
