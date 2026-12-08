# -*- coding: utf-8 -*-
"""MATLAB 测试入口的 MAT 变量名与数组形状契约。"""
from __future__ import absolute_import, division, print_function

import ast
import io
import os
import unittest

import numpy as np
from scipy.io import loadmat


PACKAGE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load_functions(relative_path, function_names):
    path = os.path.join(PACKAGE, relative_path)
    with io.open(path, "r", encoding="utf-8") as stream:
        tree = ast.parse(stream.read(), filename=path)
    selected = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in function_names
    ]
    try:
        module = ast.Module(body=selected, type_ignores=[])
    except TypeError:  # Python 2.7 / ROS Melodic AST API
        module = ast.Module(selected)
    namespace = {"np": np, "os": os}
    exec(compile(module, path, "exec"), namespace)
    return namespace


class _Object(object):
    pass


class MatlabDataContractTest(unittest.TestCase):
    def test_single_target_fields_and_column_time_match_matlab(self):
        functions = _load_functions(
            os.path.join("scripts", "integration_tests", "test_single_world_target_trajectory.py"),
            {"_plain_value", "_save_control_reference"},
        )
        result = _Object()
        result.time = np.asarray([0.0, 0.01, 0.02])
        result.q = np.zeros((3, 12))
        result.dq = np.zeros((3, 12))
        result.ddq = np.zeros((3, 12))
        path = os.path.join(PACKAGE, ".single_data_contract_test.mat")
        try:
            functions["_save_control_reference"](
                path, result, np.zeros(12),
                [0.125, 0.0, 0.065], [0.0, -np.pi / 2.0, 0.0],
                [-0.125, 0.0, 0.065], [0.0, np.pi / 2.0, 0.0],
                np.eye(4), np.eye(4), np.stack((np.eye(4), np.eye(4)), axis=2),
            )
            data = loadmat(path)
        finally:
            if os.path.isfile(path):
                os.remove(path)
        required = {
            "time", "q", "dq", "ddq", "qDesiredRef", "dqDesiredRef",
            "ddqDesiredRef", "qStart", "leftTargetXYZWorld",
            "leftTargetRPYWorld", "rightTargetXYZWorld", "rightTargetRPYWorld",
            "TWorldLeftGoal", "TWorldRightGoal", "TWorldDualGoal", "planResult",
        }
        self.assertTrue(required.issubset(data))
        self.assertEqual(data["time"].shape, (3, 1))
        self.assertEqual(data["qStart"].shape, (1, 12))
        self.assertEqual(data["TWorldDualGoal"].shape, (4, 4, 2))

    def test_continuous_target_fields_and_column_shapes_match_matlab(self):
        functions = _load_functions(
            os.path.join("scripts", "integration_tests", "test_continuous_world_targets.py"),
            {"_get", "_plain_value", "_obstacle_snapshot", "_save_result"},
        )
        cfg = _Object()
        cfg.to_dict = lambda: {"nq": 12, "robot": "runtime"}
        obstacle = _Object()
        obstacle.env = []
        obstacle.checkSelfCollision = True
        obstacle.checkEnvironment = True
        obstacle.minimumDistance = 0.01
        obstacle.maxJointStep = 0.1
        obstacle.validationStep = 0.02
        targets = np.zeros((4, 3))
        rpy = np.zeros((4, 3))
        path = os.path.join(PACKAGE, ".continuous_data_contract_test.mat")
        try:
            functions["_save_result"](
                path, cfg, obstacle, np.zeros(12),
                targets, rpy, targets, rpy, [{"success": True}] * 4,
                np.zeros((2, 12)), np.zeros((2, 12)), np.zeros((3, 12)),
                np.zeros((2, 12)), np.asarray([0.0, 0.01, 0.02]),
                np.zeros((3, 12)), np.zeros((3, 12)), np.zeros((3, 12)),
                {"valid": True}, np.zeros(4), np.zeros(4), "animation.gif",
            )
            data = loadmat(path)
        finally:
            if os.path.isfile(path):
                os.remove(path)
        required = {
            "cfg", "obstacle", "qStart", "leftTargetsWorld",
            "leftTargetRPYWorld", "rightTargetsWorld", "rightTargetRPYWorld",
            "segmentResults", "combinedRawPath", "combinedFinalPath",
            "combinedUniformTrajectory", "combinedGifPath", "combinedTime",
            "combinedQ", "combinedDQ", "combinedDDQ", "combinedValidation",
            "leftWaypointPositionErrors", "rightWaypointPositionErrors", "gifFile",
        }
        self.assertTrue(required.issubset(data))
        self.assertEqual(data["combinedTime"].shape, (3, 1))
        self.assertEqual(data["segmentResults"].shape, (4, 1))
        self.assertEqual(data["leftWaypointPositionErrors"].shape, (4, 1))
        self.assertEqual(data["rightWaypointPositionErrors"].shape, (4, 1))


if __name__ == "__main__":
    unittest.main()
