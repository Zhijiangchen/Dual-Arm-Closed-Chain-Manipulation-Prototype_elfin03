#!/usr/bin/env python3
"""Compare camera-frame geometric-center and CAD-origin variability."""
import argparse
import json
import numpy as np


def summarize(rows):
    rows = [r for r in rows if r.get('units') == 'm'
            and r.get('quality', {}).get('consistent') is True]
    if not rows:
        raise ValueError('No quality-valid poses')
    result = {'quality_valid_samples': len(rows)}
    for key, label in [('center_camera_m', 'geometric_center'), ('T_camera_cad', 'cad_origin')]:
        points = [np.asarray(r[key], dtype=float) if key == 'center_camera_m'
                  else np.asarray(r[key], dtype=float)[:3, 3]
                  for r in rows if r.get(key) is not None]
        if points:
            points = np.asarray(points)
            result[label] = {'samples': len(points),
                'mean_m': points.mean(axis=0).tolist(),
                'max_deviation_m': float(np.linalg.norm(points-points.mean(axis=0), axis=1).max())}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('history')
    parser.add_argument('--seconds', type=float, default=20)
    args = parser.parse_args()
    with open(args.history) as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows: parser.error('Empty history')
    end = max(r['capture_time_unix'] for r in rows)
    rows = [r for r in rows if end-args.seconds <= r['capture_time_unix'] <= end]
    print(json.dumps(summarize(rows), indent=2))
