from __future__ import absolute_import, division, print_function

import os
import sys
import unittest
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(PACKAGE, "src"))

try:
    import pinocchio  # noqa: F401
    PINOCCHIO_AVAILABLE = True
except ImportError:
    PINOCCHIO_AVAILABLE = False


class StageConfigurationContractTests(unittest.TestCase):
    def test_configured_nominal_pregrasp_to_grasp_approach_matches_matlab(self):
        with open(os.path.join(
                PACKAGE, "config", "pregrasp_grasp.yaml"), "r") as stream:
            config = yaml.safe_load(stream)
        self.assertAlmostEqual(
            float(config["planning"]["approachDistance"]), 0.060, places=12)
        self.assertAlmostEqual(
            float(config["planning"]["approachDuration"]), 2.0, places=12)
        expected = {
            "worldXAxis": [0.0, 1.0, 0.0],
            "minimumAlignmentDuration": .50,
            "alignmentDurationSafetyFactor": 1.10,
            "finiteDifferenceStep": 1.0e-6,
            "alignmentAngleTolerance": np.deg2rad(.05),
            "minimumProjectionNorm": 1.0e-8,
            "minimumJointSensitivity": .25,
            "positionTolerance": 2.0e-5,
            "orientationTolerance": np.deg2rad(.05),
            "dlsLambdaAbsolute": 2.0e-3,
            "dlsLambdaRelative": 2.0e-3,
            "nullSpaceGain": 1.0e-3,
            "absolutePathFeedbackGainDiagonal": [10., 10., 10., 8., 8., 8.],
            "relativePathFeedbackGainDiagonal": [10., 10., 10., 8., 8., 8.],
            "maximumPathIntegrationStep": .005,
            "pathSecondDerivativeStep": 1.0e-4,
            "validateCollision": True,
            "validationTimeBudget": 120.0,
            "allowHarvestToolContact": True,
            "contactObjectName": "harvest_object",
            "allowedContactBodyNames": ["gripper_body_l", "gripper_body_r"],
            "velocityTolerance": 1.0e-7,
            "accelerationTolerance": 1.0e-6,
        }
        for name, value in expected.items():
            if isinstance(value, float):
                self.assertAlmostEqual(config["planning"][name], value, places=14)
            else:
                self.assertEqual(config["planning"][name], value)


@unittest.skipUnless(PINOCCHIO_AVAILABLE, "Pinocchio is required for MATLAB parity")
class MatlabReferenceParityTests(unittest.TestCase):
    def test_reference_pregrasp_alignment_and_approach(self):
        from dual_elfin03_planner.dual_arm_efin3_config import dual_arm_efin3_config
        from dual_elfin03_planner.obstacle_create import obstacle_create
        from pregrasp_grasp.config import load_pregrasp_grasp_config
        from pregrasp_grasp.plan_pregrasp_to_grasp import plan_pregrasp_to_grasp

        workspace_src = os.path.abspath(os.path.join(PACKAGE, ".."))
        planner_yaml = os.path.join(
            workspace_src, "dual_elfin03_planner", "config", "dual_arm_efin3_config.yaml")
        urdf = os.path.join(
            workspace_src, "dual_elfin03_description", "urdf", "dual_arm_elfin3.urdf")
        stage = load_pregrasp_grasp_config(os.path.join(
            PACKAGE, "config", "pregrasp_grasp.yaml"))
        with open(os.path.join(PACKAGE, "config", "matlab_reference.yaml"), "r") as stream:
            reference = yaml.safe_load(stream)
        cfg = dual_arm_efin3_config(
            mounting_mode="table", base_xyz_world=[0, 0, 0],
            base_rpy_world=[0, 0, 0], yaml_path=planner_yaml, urdf_path=urdf)
        obstacle = obstacle_create(cfg)
        options = stage.planning.copy()
        # Geometry and trajectory parity are tested here; collision execution
        # already has its own strict Melodic preflight and would dominate build time.
        options.validateCollision = False
        result = plan_pregrasp_to_grasp(
            cfg, obstacle, np.asarray(reference["qPregrasp"], dtype=float), options)
        self.assertTrue(result.success, result.reason)
        np.testing.assert_allclose(result.qAligned, reference["qAligned"], atol=2.0e-7)
        np.testing.assert_allclose(result.qGrasp, reference["qGrasp"], atol=2.0e-5)
        self.assertEqual(result.q.shape[0], int(reference["sampleCount"]))
        self.assertAlmostEqual(float(result.time[-1]), float(reference["duration"]), places=10)
        self.assertEqual(result.alignmentEndIndex, int(reference["alignmentEndIndex"]))
        self.assertAlmostEqual(
            result.constraintReport.maximumVelocityRatio,
            float(reference["maximumVelocityRatio"]), places=5)
        self.assertAlmostEqual(
            result.constraintReport.maximumAccelerationRatio,
            float(reference["maximumAccelerationRatio"]), places=4)


if __name__ == "__main__":
    unittest.main()
