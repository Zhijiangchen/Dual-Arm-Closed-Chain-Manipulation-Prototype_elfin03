import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/limit_foundationpose_batch.py'
spec = importlib.util.spec_from_file_location('limit_foundationpose_batch', SCRIPT)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


class BatchPatchTest(unittest.TestCase):
    def test_preserves_source_and_can_change_batch_without_compounding(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            refine = root / 'predict_pose_refine.py'
            score = root / 'predict_score.py'
            refine.write_text('header\n    bs = 1024\nfooter\n')
            score.write_text('header\n      bs = pose_data.rgbAs.shape[0]\nfooter\n')
            batch.apply(root, 16)
            self.assertIn('bs = 16', refine.read_text())
            self.assertIn('bs = min(16, pose_data.rgbAs.shape[0])', score.read_text())
            batch.apply(root, 8)
            self.assertIn('bs = 8', refine.read_text())
            self.assertIn('bs = 1024', refine.with_suffix('.py.rrt-original').read_text())


if __name__ == '__main__':
    unittest.main()
