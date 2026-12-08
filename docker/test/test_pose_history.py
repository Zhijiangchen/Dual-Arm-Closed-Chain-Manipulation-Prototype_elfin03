import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('history', Path(__file__).resolve().parents[2]/
    'src/rrt_visual_grasp/scripts/analyze_pose_history.py')
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)


class HistoryTest(unittest.TestCase):
    def test_fixed_center_and_flipped_offset_origin_are_distinguished(self):
        rows = []
        for sign in (-1, 1):
            t = np.eye(4); t[2, 3] = .6+sign*.0755
            rows.append(dict(units='m', quality={'consistent': True},
                             center_camera_m=[0, 0, .6], T_camera_cad=t.tolist()))
        result = history.summarize(rows)
        self.assertAlmostEqual(result['geometric_center']['max_deviation_m'], 0)
        self.assertAlmostEqual(result['cad_origin']['max_deviation_m'], .0755)

    def test_bad_quality_is_excluded(self):
        with self.assertRaises(ValueError):
            history.summarize([{'quality': {'consistent': False}}])
