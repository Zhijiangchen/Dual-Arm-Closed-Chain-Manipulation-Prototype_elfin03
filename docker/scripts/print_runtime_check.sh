#!/usr/bin/env bash
set -euo pipefail
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://127.0.0.1:11311}
export ROS_HOSTNAME=${ROS_HOSTNAME:-127.0.0.1}
set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
source /ws/devel/setup.bash 2>/dev/null || true
set -u
echo "ROS_DISTRO=${ROS_DISTRO}"
python --version
if command -v dpkg-query >/dev/null 2>&1; then
  dpkg-query -W -f='[INFO] ros pinocchio package: ${Version}\n' \
    "ros-${ROS_DISTRO}-pinocchio" 2>/dev/null || true
fi
if command -v pkg-config >/dev/null 2>&1; then
  pkg-config --modversion pinocchio 2>/dev/null \
    && echo '[OK]   pkg-config pinocchio' \
    || echo '[INFO] pkg-config pinocchio metadata unavailable'
  pkg-config --modversion hpp-fcl 2>/dev/null \
    && echo '[OK]   pkg-config hpp-fcl' \
    || echo '[INFO] pkg-config hpp-fcl metadata unavailable'
fi
python - <<'PY'
from __future__ import print_function
import sys
print('Python executable:', sys.executable)
for name in ['rospy', 'numpy', 'scipy', 'matplotlib', 'PIL', 'yaml', 'rospkg', 'toppra']:
    try:
        module = __import__(name)
        print('[OK]  ', name, getattr(module, '__version__', 'loaded'))
    except Exception as exc:
        print('[MISS]', name, exc)
        if name == 'toppra' and 'melodic' not in __import__('os').environ.get('ROS_DISTRO', ''):
            raise
for name in ['pinocchio', 'hppfcl']:
    try:
        module = __import__(name)
        print('[OK]  ', name, getattr(module, '__version__', 'loaded'))
    except Exception as exc:
        print('[FAIL]', name, exc)
        raise

# Verify the TOPP-RA API generation used by the trajectory adapter.  Merely
# importing toppra is insufficient on Melodic because 0.2.2a0 predates
# AbstractGeometricPath and selectable output parametrizers.
import toppra
import toppra.algorithm as toppra_algorithm
interpolator = toppra.interpolator
if hasattr(interpolator, 'AbstractGeometricPath'):
    toppra_api = 'abstract_geometric_path'
elif hasattr(interpolator, 'Interpolator'):
    toppra_api = 'legacy_interpolator_0_2'
else:
    raise RuntimeError('Unsupported TOPP-RA geometric-path API')
if not hasattr(toppra_algorithm, 'TOPPRA'):
    raise RuntimeError('TOPP-RA reachability algorithm is unavailable')
print('[OK]   TOPP-RA adapter API:', toppra_api)
PY
python - <<'PY'
import yaml
with open('/ws/src/dual_elfin03_planner/config/dual_arm_efin3_config.yaml') as stream:
    cfg = yaml.safe_load(stream)
assert cfg['nq'] == 12
assert len(cfg['jointNames']) == cfg['nq']
assert cfg['trajectory']['preferTOPPRA'] is True
assert cfg['trajectory']['requireTOPPRA'] is True
if __import__('os').environ.get('ROS_DISTRO') == 'melodic':
    print('[OK]  dual config: nq=12, strict TOPP-RA enabled with legacy API adapter')
else:
    print('[OK]  dual config: nq=12, strict TOPP-RA enabled')
PY
