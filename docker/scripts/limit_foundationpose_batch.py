#!/usr/bin/env python3
"""Limit FoundationPose inference batch size on a local 6 GiB GPU."""
import os
from pathlib import Path
import shutil

def apply(root, size):
    if not 1 <= size <= 252:
        raise ValueError('FOUNDATIONPOSE_BATCH_SIZE must be between 1 and 252')
    edits = (
        ('predict_pose_refine.py', '    bs = 1024', '    bs = {}'.format(size)),
        ('predict_score.py', '      bs = pose_data.rgbAs.shape[0]',
         '      bs = min({}, pose_data.rgbAs.shape[0])'.format(size)),
    )
    for name, original, replacement in edits:
        path = root / name
        backup = path.with_suffix(path.suffix + '.rrt-original')
        if not backup.exists():
            shutil.copy2(path, backup)
        baseline = backup.read_text()
        if baseline.count(original) != 1:
            raise RuntimeError('Unexpected FoundationPose source in ' + str(path))
        updated = baseline.replace(original, replacement)
        if path.read_text() != updated:
            path.write_text(updated)
        print('{}: inference batch {}'.format(name, size), flush=True)


if __name__ == '__main__':
    apply(Path('/mnt/box6d/FoundationPose/learning/training'),
          int(os.environ.get('FOUNDATIONPOSE_BATCH_SIZE', '16')))
