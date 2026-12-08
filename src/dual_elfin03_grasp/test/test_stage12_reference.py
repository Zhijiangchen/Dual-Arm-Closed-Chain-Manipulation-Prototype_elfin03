from __future__ import absolute_import, division, print_function

import unittest
import numpy as np

from dual_elfin03_grasp.stage12_reference import (
    assemble_stage12_reference, joint_trajectory_to_reference)


class _Duration(object):
    def __init__(self, seconds):
        self.seconds = seconds

    def to_sec(self):
        return self.seconds


class _Point(object):
    def __init__(self, seconds, positions, velocities, accelerations):
        self.time_from_start = _Duration(seconds)
        self.positions = positions
        self.velocities = velocities
        self.accelerations = accelerations


class _Trajectory(object):
    pass


class Stage12ReferenceTest(unittest.TestCase):
    def test_assembles_stage1_hold_and_stage2_without_duplicate_join(self):
        time_1 = np.asarray([0.0, 0.1, 0.2])
        q_1 = np.vstack((np.zeros(12), np.ones(12), np.ones(12)*2.0))
        dq_1 = np.vstack((np.ones(12), np.ones(12), np.zeros(12)))
        ddq_1 = np.zeros((3, 12))
        time_2 = np.asarray([0.0, 0.1, 0.2])
        q_2 = np.vstack((q_1[-1], np.ones(12)*3.0, np.ones(12)*4.0))
        dq_2 = np.vstack((np.zeros(12), np.ones(12), np.zeros(12)))
        ddq_2 = np.zeros((3, 12))
        time, q, dq, ddq = assemble_stage12_reference(
            (time_1, q_1, dq_1, ddq_1),
            (time_2, q_2, dq_2, ddq_2), 0.3,
            [1e-12, 1e-12, 1e-12])
        np.testing.assert_allclose(time, np.arange(0.0, 0.7+1e-12, 0.1))
        np.testing.assert_allclose(q[3:6], np.tile(q_1[-1], (3, 1)))
        np.testing.assert_allclose(dq[3:6], np.zeros((3, 12)))
        np.testing.assert_allclose(q[-2:], q_2[1:])
        self.assertEqual(q.shape, dq.shape)
        self.assertEqual(q.shape, ddq.shape)

    def test_rejects_discontinuous_stage_join(self):
        time_values = np.asarray([0.0, 0.1])
        zeros = np.zeros((2, 12))
        ones = np.ones((2, 12))
        with self.assertRaises(ValueError):
            assemble_stage12_reference(
                (time_values, zeros, zeros, zeros),
                (time_values, ones, zeros, zeros), 0.3,
                [1e-12, 1e-12, 1e-12])

    def test_converts_online_joint_trajectory_and_reorders_joints(self):
        message = _Trajectory()
        expected = ["joint_{}".format(index) for index in range(12)]
        message.joint_names = list(reversed(expected))
        message.points = [
            _Point(0.0, list(reversed(range(12))),
                   list(reversed(range(12))), list(reversed(range(12)))),
            _Point(0.1, list(reversed(range(1, 13))),
                   list(reversed(range(1, 13))), list(reversed(range(1, 13)))),
        ]
        time, q, dq, ddq = joint_trajectory_to_reference(
            message, expected)
        np.testing.assert_allclose(time, [0.0, 0.1])
        np.testing.assert_allclose(q, [range(12), range(1, 13)])
        np.testing.assert_allclose(dq, q)
        np.testing.assert_allclose(ddq, q)

    def test_rejects_online_trajectory_with_missing_joint(self):
        message = _Trajectory()
        message.joint_names = ["joint_a"]
        message.points = [
            _Point(0.0, [1.0], [0.0], [0.0]),
            _Point(0.1, [1.0], [0.0], [0.0]),
        ]
        with self.assertRaises(ValueError):
            joint_trajectory_to_reference(message, ["joint_a", "joint_b"])


if __name__ == "__main__":
    unittest.main()
