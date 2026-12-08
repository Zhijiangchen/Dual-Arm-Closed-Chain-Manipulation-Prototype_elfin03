from __future__ import absolute_import, division, print_function

import os
import sys
import threading
import unittest

import numpy as np


PACKAGE_SRC = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src"))
if PACKAGE_SRC not in sys.path:
    sys.path.insert(0, PACKAGE_SRC)

from hansrobot_tcp_driver.dual_tcp_core import (  # noqa: E402
    DelayedCommandHistory,
    DualArmCommandBuffer,
    command_in_joint_order,
    finite_difference_velocity,
    limit_position_step,
    maximum_joint_error,
    retime_trajectory_to_velocity_limits,
    run_parallel_pair,
    split_dual_arm,
)


JOINT_NAMES = (
    ["l_elfin_joint{}".format(index) for index in range(1, 7)]
    + ["r_elfin_joint{}".format(index) for index in range(1, 7)])


class DualTcpCoreTest(unittest.TestCase):
    def test_position_feedback_velocity_uses_measured_sample_interval(self):
        velocity = finite_difference_velocity(
            [0.0, 0.2], [0.1, 0.1], 0.05)
        np.testing.assert_allclose(velocity, [2.0, -2.0])

    def test_independent_arm_io_calls_start_concurrently(self):
        left_entered = threading.Event()
        right_entered = threading.Event()

        def left_call():
            left_entered.set()
            self.assertTrue(right_entered.wait(0.5))
            return "left"

        def right_call():
            right_entered.set()
            self.assertTrue(left_entered.wait(0.5))
            return "right"

        self.assertEqual(
            run_parallel_pair(left_call, right_call), ("left", "right"))

    def test_reorders_and_splits_exact_dual_joint_contract(self):
        source_names = list(reversed(JOINT_NAMES))
        source_values = list(range(12))
        ordered = command_in_joint_order(
            source_names, source_values, JOINT_NAMES)
        self.assertEqual(ordered, list(reversed(source_values)))
        left, right = split_dual_arm(ordered)
        self.assertEqual(left, ordered[:6])
        self.assertEqual(right, ordered[6:])

    def test_rejects_missing_or_duplicate_joint_names(self):
        with self.assertRaises(ValueError):
            command_in_joint_order(JOINT_NAMES[:-1], [0.0] * 11, JOINT_NAMES)
        duplicated = list(JOINT_NAMES)
        duplicated[-1] = duplicated[0]
        with self.assertRaises(ValueError):
            command_in_joint_order(duplicated, [0.0] * 12, JOINT_NAMES)

    def test_position_step_is_bounded_by_joint_velocity(self):
        limited = limit_position_step(
            previous=[0.0, 0.0], target=[1.0, -1.0],
            velocity_limits=[2.0, 4.0], period=0.1,
            velocity_scale=0.5)
        np.testing.assert_allclose(limited, [0.1, -0.2])

    def test_planned_trajectory_interpolation_preserves_matlab_reference(self):
        buffer_ = DualArmCommandBuffer(2)
        buffer_.set_trajectory([
            (0.0, [0.0, 0.0], [0.0, 0.0]),
            (2.0, [2.0, -2.0], [1.0, -1.0]),
        ], start_time=10.0)
        q, dq, complete = buffer_.sample(11.0)
        np.testing.assert_allclose(q, [1.0, -1.0])
        np.testing.assert_allclose(dq, [0.5, -0.5])
        self.assertFalse(complete)

    def test_streaming_reference_has_priority_and_times_out(self):
        buffer_ = DualArmCommandBuffer(2)
        buffer_.set_streaming([0.2, -0.2], [0.1, -0.1], stamp=5.0)
        q, dq, source = buffer_.command(
            now=5.01, streaming_timeout=0.02,
            measured_q=[0.0, 0.0])
        self.assertEqual(source, "streaming")
        np.testing.assert_allclose(q, [0.2, -0.2])
        q, dq, source = buffer_.command(
            now=5.03, streaming_timeout=0.02,
            measured_q=[0.3, -0.3])
        self.assertEqual(source, "hold")
        np.testing.assert_allclose(q, [0.3, -0.3])

    def test_trajectory_is_retimed_to_real_output_velocity(self):
        points = [
            (0.0, [0.0, 0.0], [0.0, 0.0]),
            (1.0, [1.0, -0.5], [1.0, -0.5]),
        ]
        retimed, factor = retime_trajectory_to_velocity_limits(
            points, velocity_limits=[1.0, 1.0], velocity_scale=0.5)
        self.assertAlmostEqual(factor, 2.0)
        self.assertAlmostEqual(retimed[-1][0], 2.0)
        np.testing.assert_allclose(retimed[-1][2], [0.5, -0.25])

    def test_completed_trajectory_keeps_final_position_target(self):
        buffer_ = DualArmCommandBuffer(2)
        buffer_.set_trajectory([
            (0.0, [0.0, 0.0], [0.0, 0.0]),
            (1.0, [1.0, -1.0], [0.0, 0.0]),
        ], start_time=10.0)
        q, _, source = buffer_.command(12.0, 0.02, [0.2, -0.2])
        self.assertEqual(source, "trajectory_hold")
        np.testing.assert_allclose(q, [1.0, -1.0])
        q, _, source = buffer_.command(13.0, 0.02, [0.3, -0.3])
        self.assertEqual(source, "trajectory_hold")
        np.testing.assert_allclose(q, [1.0, -1.0])

    def test_following_reference_uses_lookahead_delayed_command(self):
        history = DelayedCommandHistory(2)
        history.reset(10.0, [0.0, 0.0])
        history.append(10.1, [0.1, -0.1])
        history.append(10.2, [0.2, -0.2])
        np.testing.assert_allclose(
            history.reference(10.25, 0.20), [0.05, -0.05])

    def test_maximum_joint_error_reports_offending_joint(self):
        error, index = maximum_joint_error(
            [0.0, 0.2, 0.0], [0.0, 0.0, 0.1])
        self.assertAlmostEqual(error, 0.2)
        self.assertEqual(index, 1)


if __name__ == "__main__":
    unittest.main()
