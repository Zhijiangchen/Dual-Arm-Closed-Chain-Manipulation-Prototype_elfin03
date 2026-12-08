import unittest
import numpy as np
from rrt_visual_grasp.sampling import collect_window


class SamplingTest(unittest.TestCase):
    def run_sampling(self, read, params=None):
        self.t = 100.
        self.events = []
        def sleep(dt): self.t += dt
        return collect_window(lambda: read(self.t), params or {}, self.events.append,
                              lambda: False, clock=lambda: self.t, sleep=sleep)

    def pose(self, stamp):
        return dict(capture_time_unix=stamp, units='m', quality={'consistent': True},
                    T_camera_cad=np.eye(4).tolist())

    def test_old_frame_excluded_first_new_frame_anchors_window(self):
        def read(t):
            return self.pose(99 if t < 103 else 101+int((t-103)//2)*2)
        window, _, diag = self.run_sampling(read)
        self.assertEqual(window.start, 101)
        self.assertEqual(window.stamps[0], 101)
        self.assertTrue(window.ready(self.t))
        self.assertEqual(diag['attempt'], 1)

    def test_failed_window_retries_with_no_old_samples(self):
        def read(t):
            return self.pose(100 if t < 127 else 127+int((t-127)//2)*2)
        window, _, diag = self.run_sampling(read)
        self.assertEqual(diag['attempt'], 2)
        self.assertGreaterEqual(window.stamps[0], 127)
        self.assertEqual(len(diag['previous_attempts']), 1)

    def test_attempts_are_bounded_for_stale_data(self):
        with self.assertRaises(ValueError):
            self.run_sampling(lambda t: self.pose(99), {'sampling_max_attempts': 2})
        self.assertEqual([e['status'] for e in self.events], ['RETRYING', 'FAILED'])
        self.assertLess(self.t, 341)
