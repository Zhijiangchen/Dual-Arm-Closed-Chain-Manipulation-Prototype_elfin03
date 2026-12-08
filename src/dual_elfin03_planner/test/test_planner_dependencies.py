#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import absolute_import, division, print_function

import unittest

from dual_elfin03_planner.planner_dependencies import (
    _absolute_module_name,
    resolve_callable,
)


class PlannerDependenciesTest(unittest.TestCase):
    def test_package_local_name_is_absolute_for_python2(self):
        self.assertEqual(
            _absolute_module_name(".rrt_planning_portfolio"),
            "dual_elfin03_planner.rrt_planning_portfolio",
        )

    def test_rrt_planning_portfolio_resolves(self):
        callback = resolve_callable(
            None,
            ".rrt_planning_portfolio",
            "rrt_planning_portfolio",
            "RRT_planning_portfolio",
        )
        self.assertTrue(callable(callback))


if __name__ == "__main__":
    unittest.main()
