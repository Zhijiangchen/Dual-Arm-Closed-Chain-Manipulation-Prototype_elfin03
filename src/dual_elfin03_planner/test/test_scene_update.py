import unittest
import numpy as np
from dual_elfin03_planner.config_node import ConfigNode
from dual_elfin03_planner.scene_update import update_scene


class SceneUpdateTest(unittest.TestCase):
    def test_replaces_only_object_without_double_counting_margin(self):
        cfg = ConfigNode.from_mapping({'environment': {'harvestRegion': {'safetyMargin': [.005]*3},
            'boxes': [{'name': 'table', 'xyz': [0, 0, 0]},
                      {'name': 'harvest_object', 'safetyMargin': [.005]*3}]}})
        scene = dict(xyz=[.2, .1, .3], rpy=[0, 0, 1], size=[.1, .2, .3])
        update_scene(cfg, scene)
        np.testing.assert_allclose(cfg.environment.boxes[1].size, scene['size'])
        np.testing.assert_allclose(cfg.environment.boxes[1].xyz, scene['xyz'])
        self.assertEqual(cfg.environment.boxes[0].xyz, [0, 0, 0])
        scene['xyz'] = [float('nan'), 0, 0]
        with self.assertRaises(ValueError): update_scene(cfg, scene)
