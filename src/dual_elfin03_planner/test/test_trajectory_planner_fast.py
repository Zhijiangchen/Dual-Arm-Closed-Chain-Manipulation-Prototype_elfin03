# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import unittest
import numpy as np

from dual_elfin03_planner.config_node import ConfigNode
from dual_elfin03_planner.plan_rrt_trajectory_fast import (
    align_timed_trajectory_to_control_grid,
    make_search_obstacle,
    normalize_trajectory_output,
)


class FastTrajectoryHelperTest(unittest.TestCase):
    def test_search_fast_mode_does_not_mutate_strict_certificate(self):
        strict = ConfigNode.from_mapping({
            "maxJointStep": [0.1, 0.1],
            "validationStep": 0.05,
            "fastFixedBaseContact": {
                "enabled": True,
                "exactCombinedMode": False,
                "combinedSearchMode": False,
                "backendMode": "exact_static_dual_pass",
            },
        })
        options = ConfigNode.from_mapping({
            "searchResolutionScale": 2.0,
            "maximumSearchJointStep": [0.2, 0.2],
            "searchStepSize": 0.1,
            "rrtTimeBudget": 1.0,
            "randomSeed": 1,
            "useCombinedFastSearchCollision": True,
        })
        search = make_search_obstacle(strict, options)
        self.assertTrue(search.fastFixedBaseContact.exactCombinedMode)
        self.assertTrue(search.fastFixedBaseContact.combinedSearchMode)
        self.assertFalse(strict.fastFixedBaseContact.exactCombinedMode)
        self.assertFalse(strict.fastFixedBaseContact.combinedSearchMode)

    def test_normalize_transposed(self):
        cfg = ConfigNode.from_mapping({'nq':2,'jointNames':['j1','j2']})
        control = ConfigNode.from_mapping({
            'time':[0.0,0.1,0.2],
            'q':[[0.0,0.1,0.2],[0.0,-0.1,-0.2]],
            'dq':[[0.0,1.0,0.0],[0.0,-1.0,0.0]],
            'ddq':[[0.0,0.0,0.0],[0.0,0.0,0.0]],
        })
        trajectory = normalize_trajectory_output(control,cfg,0.1)
        self.assertEqual(trajectory.q.shape,(3,2))

    def test_grid_alignment(self):
        trajectory = ConfigNode.from_mapping({
            'time':np.asarray([0.0,0.15,0.30]),
            'velocity':np.ones((3,2)),
            'acceleration':np.ones((3,2)),
        })
        report = ConfigNode.from_mapping({
            'actualTime':0.30,
            'maximumVelocityRatio':0.5,
            'maximumAccelerationRatio':0.4,
        })
        trajectory, report = align_timed_trajectory_to_control_grid(
            trajectory,report,0.1,1.001)
        self.assertAlmostEqual(report.actualTime,0.3)
        self.assertTrue(report.controlGridAligned)


if __name__ == '__main__':
    unittest.main()
