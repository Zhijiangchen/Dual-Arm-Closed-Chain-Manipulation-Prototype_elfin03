import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from rrt_visual_grasp.pose_window import PoseWindow, grasp_targets


class PoseWindowTest(unittest.TestCase):
    def test_diagnostics_distinguish_unique_frames_from_polling(self):
        w = PoseWindow(100)
        d = self.sample(101); d['received_time_unix'] = 107
        self.assertFalse(w.add(d, 107))
        self.assertFalse(w.add(d, 108))
        self.assertTrue(w.add(self.sample(110), 111))
        report = w.diagnostics(125)
        self.assertEqual(report['first_observation_counts'], {'too_old': 1, 'accepted': 1})
        self.assertEqual(report['repeat_reads'], 1)
        self.assertEqual(report['return_latency_seconds']['max'], 6)
        self.assertEqual(report['accepted_count'], 1)
        self.assertIn('minimum_samples', report['unmet_conditions'])
        self.assertIn('start_coverage', report['unmet_conditions'])
        self.assertIn('end_coverage', report['unmet_conditions'])
        self.assertIn('latest_sample_fresh', report['unmet_conditions'])

    def test_diagnostics_ready_and_invalid_pose(self):
        w = PoseWindow(100)
        bad = self.sample(100); bad['T_camera_cad'] = []
        with self.assertRaises(ValueError): w.add(bad, 100)
        for stamp in [101, 105, 110, 115, 119]:
            self.assertTrue(w.add(self.sample(stamp), stamp))
        self.assertTrue(w.ready(120))
        report = w.diagnostics(120)
        self.assertEqual(report['unmet_conditions'], [])
        self.assertEqual(report['first_observation_counts']['invalid_pose'], 1)

    def test_cuboid_flips_keep_center_and_semantic_axes(self):
        mapping = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])
        reference = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])
        center = np.array([.1, .2, .5]); local = np.array([0, 0, .0755])
        w = PoseWindow(0, minimum_samples=2, cad_to_object=mapping,
                       center_cad=local, cuboid_symmetry=True, reference_rotation=reference)
        for stamp, signs in enumerate(((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))):
            t = np.eye(4)
            t[:3, :3] = reference.dot(mapping[:3, :3].T).dot(np.diag(signs))
            t[:3, 3] = center-t[:3, :3].dot(local)
            data = self.sample(stamp); data['T_camera_cad'] = t.tolist()
            data['center_cad_m'] = local.tolist(); data['center_camera_m'] = center.tolist()
            w.add(data, stamp)
        for t in w.samples:
            np.testing.assert_allclose(t[:3, :3], reference, atol=1e-9)
            np.testing.assert_allclose(t[:3, 3]+t[:3, :3].dot(local), center, atol=1e-9)
        np.testing.assert_allclose(w.mean()[:3, :3], reference, atol=1e-9)

    def test_symmetry_does_not_hide_translation_or_non_equivalent_rotation(self):
        w = PoseWindow(0, minimum_samples=2, cuboid_symmetry=True,
                       reference_rotation=np.eye(3), center_cad=[0, 0, .0755])
        w.add(self.sample(0), 0)
        d = self.sample(1, .2); a = np.radians(30)
        d['T_camera_cad'][0][:3] = [np.cos(a), -np.sin(a), 0]
        d['T_camera_cad'][1][:3] = [np.sin(a), np.cos(a), 0]
        w.add(d, 1)
        self.assertAlmostEqual(w.samples[1][0, 3]-w.samples[0][0, 3], .2)
        self.assertAlmostEqual(w.samples[1][1, 0], .5)

    def test_wrong_cloud_model_center_is_rejected(self):
        w = PoseWindow(0, cuboid_symmetry=True, center_cad=[0, 0, .0755])
        d = self.sample(0); d['center_cad_m'] = [0, 0, 0]
        with self.assertRaises(ValueError): w.add(d, 0)

    def test_mean_preserves_average_center_under_small_rotation_changes(self):
        w = PoseWindow(0, minimum_samples=2, center_cad=[0, 0, .0755])
        center = np.array([.1, .2, .5])
        for stamp, angle in enumerate((-5, 5)):
            a = np.radians(angle)
            r = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            t = np.eye(4); t[:3, :3] = r; t[:3, 3] = center-r.dot(w.center_cad)
            d = self.sample(stamp); d['T_camera_cad'] = t.tolist(); w.add(d, stamp)
        mean = w.mean()
        np.testing.assert_allclose(mean[:3, 3]+mean[:3, :3].dot(w.center_object), center)

    def sample(self, stamp, x=0.0):
        t = np.eye(4); t[0, 3] = x
        return dict(T_camera_cad=t.tolist(), capture_time_unix=stamp,
                    units='m', quality={'consistent': True})

    def test_requires_new_full_window_and_unique_captures(self):
        window = PoseWindow(100, duration=20, minimum_samples=3)
        self.assertFalse(window.add(self.sample(99), 100))
        self.assertTrue(window.add(self.sample(100), 100))
        self.assertFalse(window.add(self.sample(100), 101))
        self.assertTrue(window.add(self.sample(110, .01), 110))
        self.assertFalse(window.ready(119))
        self.assertTrue(window.add(self.sample(120, .02), 120))
        self.assertTrue(window.ready(120))
        self.assertAlmostEqual(window.mean()[0, 3], .01)

    def test_rejects_bad_quality_stale_and_invalid_rotation(self):
        window = PoseWindow(100)
        bad = self.sample(100); bad['quality']['consistent'] = False
        self.assertFalse(window.add(bad, 100))
        self.assertFalse(window.add(self.sample(100), 130))
        bad = self.sample(101); bad['T_camera_cad'][0][0] = 2
        with self.assertRaises(ValueError): window.add(bad, 101)

    def test_rotation_wrap_does_not_average_to_zero(self):
        w = PoseWindow(0, minimum_samples=2)
        for stamp, angle in [(0, 179), (20, -179)]:
            d = self.sample(stamp); a = np.radians(angle)
            d['T_camera_cad'] = [[np.cos(a), -np.sin(a), 0, 0],
                                   [np.sin(a), np.cos(a), 0, 0],
                                   [0, 0, 1, 0], [0, 0, 0, 1]]
            w.add(d, stamp)
        self.assertAlmostEqual(w.mean()[0, 0], -1, places=6)

    def test_frame_change_cannot_mix_coordinate_systems(self):
        w = PoseWindow(0)
        first = self.sample(0); first['camera_frame'] = 'color'
        w.add(first, 0)
        second = self.sample(1); second['camera_frame'] = 'depth'
        with self.assertRaises(ValueError): w.add(second, 1)

    def test_tcp_offset_is_in_object_frame_and_pregrasp_is_negative_tcp_z(self):
        obj = np.eye(4); obj[0, 3] = 1
        tool = np.eye(4); tool[2, 3] = .1
        grasp, pre = grasp_targets(obj, tool, .06)
        np.testing.assert_allclose(grasp[:3, 3], [1, 0, .1])
        np.testing.assert_allclose(pre[:3, 3], [1, 0, .04])


if __name__ == '__main__': unittest.main()
