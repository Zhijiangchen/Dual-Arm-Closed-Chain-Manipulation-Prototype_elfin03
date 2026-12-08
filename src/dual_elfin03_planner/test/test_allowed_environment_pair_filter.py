#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import unittest

from dual_elfin03_planner.allowed_environment_pair_filter import (
    metadata_is_allowed_environment_pair,
    resolve_allowed_base_contact_pairs,
    resolve_allowed_environment_pairs,
)
from dual_elfin03_planner.config_node import ConfigNode


class AllowedEnvironmentPairFilterTest(unittest.TestCase):
    def test_resolves_only_explicit_known_pairs(self):
        pairs = resolve_allowed_environment_pairs(
            [["gripper_l", "harvest_object"],
             ["gripper_r", "harvest_object"]],
            ["gripper_l", "gripper_r", "forearm_l"],
            ["table", "harvest_object"],
        )
        self.assertEqual(
            pairs,
            set((("gripper_l", "harvest_object"),
                 ("gripper_r", "harvest_object"))),
        )

    def test_rejects_unknown_pair_like_matlab_backend(self):
        with self.assertRaises(ValueError):
            resolve_allowed_environment_pairs(
                [["unknown_body", "harvest_object"]],
                ["gripper_l"],
                ["harvest_object"],
            )

    def test_expands_base_mount_whitelist_cartesian_product(self):
        pairs = resolve_allowed_base_contact_pairs(
            ["base_l", "base_r"], ["table", "pedestal"])
        self.assertEqual(pairs, set((
            ("base_l", "table"),
            ("base_l", "pedestal"),
            ("base_r", "table"),
            ("base_r", "pedestal"),
        )))

    def test_only_environment_metadata_is_skipped(self):
        allowed = set((("gripper_l", "harvest_object"),))
        environment = ConfigNode.from_mapping({
            "kind": "environment",
            "robotBodyName": "gripper_l",
            "environmentName": "harvest_object",
        })
        forbidden = ConfigNode.from_mapping({
            "kind": "environment",
            "robotBodyName": "forearm_l",
            "environmentName": "harvest_object",
        })
        self_pair = ConfigNode.from_mapping({
            "kind": "self",
            "robotBodyName": "gripper_l",
            "environmentName": "harvest_object",
        })
        self.assertTrue(metadata_is_allowed_environment_pair(environment, allowed))
        self.assertFalse(metadata_is_allowed_environment_pair(forbidden, allowed))
        self.assertFalse(metadata_is_allowed_environment_pair(self_pair, allowed))


if __name__ == "__main__":
    unittest.main()
