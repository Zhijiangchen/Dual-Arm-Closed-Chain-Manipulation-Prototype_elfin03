"""Placed geometry must exclude contact search and compliant compression."""
import unittest
import numpy as np
from dual_elfin03_grasp.transport_scene import placed_object_pose, check_transport_orientation
from dual_elfin03_hybrid_force_position.core import (
    TransportBaselineCapture, transport_grasp_target)


class TransportSceneTest(unittest.TestCase):
    def test_left_only_rotation_is_reported_and_translation_allowed(self):
        left = np.eye(4); right = np.eye(4)
        moved = left.copy(); moved[:3, 3] = [.1, .2, .3]
        np.testing.assert_allclose(check_transport_orientation(moved, right, left, right, 5.), [0., 0.])
        a = np.radians(6.)
        moved[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
        with self.assertRaises(ValueError) as exc:
            check_transport_orientation(moved, right, left, right, 5.)
        self.assertIn('left', str(exc.exception))
        # A new cycle captures its own orientation, not the preceding cycle's.
        np.testing.assert_allclose(check_transport_orientation(moved, right, moved, right, 5.), [0., 0.], atol=1e-6)

    def test_measured_baseline_and_compliance_round_trip(self):
        source = np.eye(4); source[:3, 3] = [.03, -.11, .0755]
        left = np.eye(4); left[:3, 3] = [-.12, -.11, .0755]
        # Actual contact differs from the nominal grasp target.
        left[0, 3] += .025
        right = left.copy(); right[0, 3] = .11
        capture = TransportBaselineCapture()
        baseline = capture.step(True, left, right, source, .012)
        placed = source.copy()
        placed[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        placed[:3, 3] += [.1, -.2, .05]
        targets = transport_grasp_target(placed, np.zeros(6), np.zeros(6),
            baseline[1], baseline[2], .022, baseline[4], 0., 0.)
        for tcp, object_tcp in zip(targets[:2], baseline[1:3]):
            np.testing.assert_allclose(
                placed_object_pose(tcp, object_tcp, .022, baseline[4]), placed,
                atol=1e-12)

    def test_no_transport_does_not_move_object_for_contact_search(self):
        source = np.eye(4); source[2, 3] = .0755
        actual = np.eye(4); actual[0, 3] = -.09
        object_tcp = np.linalg.solve(source, actual)
        np.testing.assert_allclose(placed_object_pose(actual, object_tcp, 0., 0.), source)
