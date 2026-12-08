"""Update the existing harvest-object collision entry from a cycle snapshot."""
import numpy as np


def update_scene(cfg, scene):
    if not scene:
        return
    for key in ('xyz', 'rpy', 'size'):
        v = np.asarray(scene[key], dtype=float)
        if v.shape != (3,) or not np.all(np.isfinite(v)) or (key == 'size' and np.any(v <= 0)):
            raise ValueError('Invalid visual scene '+key)
    region = cfg.environment.harvestRegion
    region.xyz = np.asarray(scene['xyz']); region.rpy = np.asarray(scene['rpy'])
    region.size = np.asarray(scene['size'])
    found = False
    for obj in cfg.environment.boxes:
        if obj.name == 'harvest_object':
            obj.xyz = region.xyz.copy(); obj.rpy = region.rpy.copy()
            obj.size = region.size.copy()
            found = True
    if not found:
        raise ValueError('harvest_object collision geometry is missing')
