from __future__ import absolute_import, division, print_function

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "src")))

from dual_elfin03_planner.getpregrasp_grasp_pose import get_pregrasp_grasp_pose
from dual_elfin03_planner.collision_utils import frame_parent_joint


class _MelodicFrameStub(object):
    """Pinocchio 2.x Frame exposes ``parent`` instead of ``parentJoint``."""

    def __init__(self, parent):
        self.parent = parent


class _ModernFrameStub(object):
    def __init__(self, parent_joint):
        self.parentJoint = parent_joint


class DualGeometryTest(unittest.TestCase):
    def test_frame_parent_joint_supports_melodic_and_modern_pinocchio(self):
        self.assertEqual(frame_parent_joint(_MelodicFrameStub(3)), 3)
        self.assertEqual(frame_parent_joint(_ModernFrameStub(4)), 4)

    def test_matlab_four_argument_signature_uses_fixed_six_centimetre_retreat(self):
        _, pregrasp, grasp = get_pregrasp_grasp_pose(
            [0.0, 0.0, 0.2], [0.0, 0.0, 0.0], 0.06, 0.06
        )
        for side in ("left", "right"):
            grasp_pose = getattr(grasp, side)
            pregrasp_pose = getattr(pregrasp, side)
            local_delta = np.dot(
                grasp_pose[0:3, 0:3].T,
                pregrasp_pose[0:3, 3] - grasp_pose[0:3, 3],
            )
            self.assertTrue(np.allclose(local_delta, [0.0, 0.0, -0.06]))

    def test_pregrasp_is_local_z_retreat(self):
        object_pose, pregrasp, grasp = get_pregrasp_grasp_pose(
            [0.0, 0.0, 0.2], [0.0, 0.0, 0.0], 0.06, 0.06, 0.06
        )
        self.assertTrue(np.allclose(object_pose[0:3, 3], [0.0, 0.0, 0.2]))
        for side in ("left", "right"):
            grasp_pose = getattr(grasp, side)
            pregrasp_pose = getattr(pregrasp, side)
            self.assertTrue(np.allclose(
                pregrasp_pose[0:3, 0:3], grasp_pose[0:3, 0:3]
            ))
            local_delta = np.dot(
                grasp_pose[0:3, 0:3].T,
                pregrasp_pose[0:3, 3] - grasp_pose[0:3, 3],
            )
            self.assertTrue(np.allclose(local_delta, [0.0, 0.0, -0.06]))


if __name__ == "__main__":
    unittest.main()
