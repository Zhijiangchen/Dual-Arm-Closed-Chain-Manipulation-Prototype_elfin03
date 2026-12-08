from __future__ import absolute_import, division, print_function

import unittest

from dual_elfin03_planner.config_node import ConfigNode
from pregrasp_grasp.validation_environment import (
    validation_obstacle_with_allowed_contacts)


class _RuntimeHandle(object):
    def __deepcopy__(self, _memo):
        raise AssertionError("Pinocchio/HPP-FCL runtime handles must not be deep-copied")


class ValidationEnvironmentTest(unittest.TestCase):
    def test_preserves_runtime_handles_and_only_overrides_allowed_contacts(self):
        obstacle = ConfigNode.from_mapping({
            "nq": 12,
            "robot": _RuntimeHandle(),
            "geometryModel": _RuntimeHandle(),
            "allowedEnvironmentContactPairs": [["old", "pair"]],
        })
        clone = validation_obstacle_with_allowed_contacts(
            obstacle, [["gripper_body_l", "harvest_object"]])
        self.assertIsNot(clone, obstacle)
        self.assertIs(clone.robot, obstacle.robot)
        self.assertIs(clone.geometryModel, obstacle.geometryModel)
        self.assertEqual(
            clone.allowedEnvironmentContactPairs,
            [["gripper_body_l", "harvest_object"]])
        self.assertEqual(
            obstacle.allowedEnvironmentContactPairs, [["old", "pair"]])


if __name__ == "__main__":
    unittest.main()
