#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import, division, print_function

import os
import sys
import unittest

import numpy as np

PACKAGE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if PACKAGE not in sys.path:
    sys.path.insert(0, PACKAGE)

from dual_elfin03_hybrid_force_position.core import (  # noqa: E402
    TransportBaselineCapture, transport_grasp_target)


class HybridCoreTest(unittest.TestCase):
    def test_baseline_capture_and_compliant_transport_target_match_matlab(self):
        object_pose = np.eye(4)
        left = np.eye(4); left[:3, 3] = [0.0, 0.1, 0.2]
        right = np.eye(4); right[:3, 3] = [0.0, -0.1, 0.2]
        baseline = TransportBaselineCapture()
        captured = baseline.step(True, left, right, object_pose, 0.002)
        self.assertTrue(captured[-1])
        desired_object = object_pose.copy(); desired_object[2, 3] = 0.3
        values = transport_grasp_target(
            desired_object, np.r_[np.ones(3), np.zeros(3)],
            np.r_[2.0*np.ones(3), np.zeros(3)],
            captured[1], captured[2], 0.006, captured[4], 0.004, 0.008)
        left_desired, right_desired, left_twist, right_twist = values[:4]
        np.testing.assert_allclose(left_desired[:3, 3], [0.0, 0.1, 0.502])
        np.testing.assert_allclose(right_desired[:3, 3], [0.0, -0.1, 0.502])
        np.testing.assert_allclose(left_twist[:3], [1.0, 1.0, 1.002])
        np.testing.assert_allclose(right_twist[:3], [1.0, 1.0, 1.002])


if __name__ == "__main__":
    unittest.main()
