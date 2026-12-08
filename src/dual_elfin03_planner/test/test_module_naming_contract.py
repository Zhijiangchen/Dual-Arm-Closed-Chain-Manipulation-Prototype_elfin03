#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import ast
import os
import unittest


class ModuleNamingContractTest(unittest.TestCase):
    def setUp(self):
        self.package_root = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", "src", "dual_elfin03_planner"))

    def test_four_matlab_entry_modules_exist(self):
        for name in (
            "plan_rrt_trajectory_fast.py",
            "plan_world_target_rrt.py",
            "prepare_collision_fast_mode.py",
            "prepare_rrt_parallel_pool.py",
        ):
            self.assertTrue(
                os.path.isfile(os.path.join(self.package_root, name)), name)

    def test_package_local_imports_are_relative_and_resolve(self):
        module_names = set(
            os.path.splitext(name)[0]
            for name in os.listdir(self.package_root)
            if name.endswith(".py"))
        failures = []
        for directory, _, filenames in os.walk(self.package_root):
            for filename in filenames:
                if not filename.endswith(".py"):
                    continue
                path = os.path.join(directory, filename)
                with open(path, "rb") as stream:
                    tree = ast.parse(stream.read(), filename=path)
                for node in ast.walk(tree):
                    if not isinstance(node, ast.ImportFrom):
                        continue
                    if node.level == 0 and node.module:
                        if node.module.split(".")[0] in module_names:
                            failures.append(
                                "{}:{} absolute local import {}".format(
                                    path, node.lineno, node.module))
                    elif node.level > 0 and node.module:
                        target_directory = directory
                        for _ in range(node.level - 1):
                            target_directory = os.path.dirname(target_directory)
                        target = os.path.join(
                            target_directory, *node.module.split("."))
                        if not (os.path.isfile(target + ".py") or
                                os.path.isfile(os.path.join(
                                    target, "__init__.py"))):
                            failures.append(
                                "{}:{} unresolved relative import {}".format(
                                    path, node.lineno, node.module))
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
