from __future__ import division
import numpy as np


def transform(value):
    t = np.asarray(value, dtype=float)
    if (t.shape != (4, 4) or not np.all(np.isfinite(t)) or
            not np.allclose(t[3], [0, 0, 0, 1], atol=1e-6) or
            not np.allclose(t[:3, :3].T.dot(t[:3, :3]), np.eye(3), atol=1e-3) or
            abs(np.linalg.det(t[:3, :3])-1) > 1e-3):
        raise ValueError('Expected finite rigid 4x4 transform in meters')
    return t


def quaternion(rotation):
    # Davenport eigenproblem; xyzw, invariant to quaternion sign.
    r = rotation
    k = np.array([
        [r[0,0]-r[1,1]-r[2,2], r[1,0]+r[0,1], r[2,0]+r[0,2], r[2,1]-r[1,2]],
        [r[1,0]+r[0,1], r[1,1]-r[0,0]-r[2,2], r[2,1]+r[1,2], r[0,2]-r[2,0]],
        [r[2,0]+r[0,2], r[2,1]+r[1,2], r[2,2]-r[0,0]-r[1,1], r[1,0]-r[0,1]],
        [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1], np.trace(r)]])
    return np.linalg.eigh(k)[1][:, -1]


def rotation(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def grasp_targets(world_object, object_tcp, distance):
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError('approach distance must be positive')
    grasp = transform(world_object).dot(transform(object_tcp))
    pre = grasp.copy(); pre[:3, 3] -= distance * grasp[:3, 2]
    return grasp, pre


class PoseWindow(object):
    def __init__(self, start, duration=20., minimum_samples=5, max_age=5.,
                 cad_to_object=None, center_cad=None, cuboid_symmetry=False,
                 reference_rotation=None):
        if not all(np.isfinite(v) for v in [start, duration, max_age]):
            raise ValueError('Nonfinite window timing')
        if duration <= 0 or max_age <= 0 or minimum_samples < 2:
            raise ValueError('Invalid window configuration')
        self.start, self.duration = start, duration
        self.minimum_samples, self.max_age = minimum_samples, max_age
        self.samples, self.stamps = [], []
        self.identity = None
        # T_cad_object maps semantic object coordinates INTO CAD coordinates.
        self.mapping = transform(np.eye(4) if cad_to_object is None else cad_to_object)
        self.center_cad = np.asarray([0, 0, 0] if center_cad is None else center_cad, dtype=float).reshape(3)
        if not np.all(np.isfinite(self.center_cad)): raise ValueError('Invalid CAD center')
        self.center_object = self.mapping[:3, :3].T.dot(self.center_cad-self.mapping[:3, 3])
        self.cuboid_symmetry = cuboid_symmetry
        ref = np.eye(4)
        if reference_rotation is not None: ref[:3, :3] = reference_rotation
        self.reference = transform(ref)[:3, :3]
        self.centers = []
        self.symmetry_corrections = 0
        self.observed = set()
        self.first_observation_counts = {}
        self.repeat_reads = 0
        self.return_latencies = []
        self.observation_ages = []

    def add(self, data, now):
        key = repr(data.get('capture_time_unix'))
        first = key not in self.observed
        self.observed.add(key)
        self.last_reason = 'invalid_pose'
        try:
            accepted = self._add(data, now)
            if accepted: self.last_reason = 'accepted'
            return accepted
        finally:
            if first:
                reason = self.last_reason
                self.first_observation_counts[reason] = self.first_observation_counts.get(reason, 0)+1
                for field, values, fallback in (
                        ('received_time_unix', self.return_latencies, None),
                        (None, self.observation_ages, now)):
                    try:
                        end = data.get(field) if field else fallback
                        age = float(end)-float(data['capture_time_unix'])
                        if np.isfinite(age): values.append(age)
                    except (TypeError, ValueError, KeyError): pass
            else:
                self.repeat_reads += 1

    def _reject(self, reason):
        self.last_reason = reason
        return False

    def _add(self, data, now):
        stamp = float(data['capture_time_unix'])
        if not np.isfinite(stamp): return self._reject('invalid_timestamp')
        if stamp < self.start: return self._reject('before_window')
        if stamp > self.start+self.duration: return self._reject('after_window')
        if stamp > now+.1: return self._reject('future_timestamp')
        if now-stamp > self.max_age: return self._reject('too_old')
        if self.stamps and stamp <= self.stamps[-1]: return self._reject('duplicate_or_out_of_order')
        if data.get('units') != 'm': return self._reject('invalid_units')
        if data.get('quality', {}).get('consistent') is not True: return self._reject('quality_invalid')
        identity = (data.get('camera_frame', ''), data.get('class_id', 0))
        if self.identity is not None and identity != self.identity:
            self.last_reason = 'identity_changed'
            raise ValueError('Camera frame or object class changed within sampling window')
        keys = ('T_camera_cad',) if self.cuboid_symmetry else ('T_camera_object', 'T_camera_cad', 'pose_camera_object')
        value = next((data[key] for key in keys
                      if key in data), None)
        raw = transform(value)
        if self.cuboid_symmetry and 'center_cad_m' in data:
            reported = np.asarray(data['center_cad_m'], dtype=float)
            if reported.shape != (3,) or not np.allclose(reported, self.center_cad, atol=1e-4):
                self.last_reason = 'cad_center_mismatch'
                raise ValueError('Cloud CAD center differs from configured CAD model')
        center = raw[:3, :3].dot(self.center_cad)+raw[:3, 3]
        t = raw.dot(self.mapping)
        if self.cuboid_symmetry:
            # Match the first frame to the declared placement convention, then
            # subsequent frames to that first frame (no cumulative axis drift).
            reference = self.samples[0][:3, :3] if self.samples else self.reference
            rotations = [t[:3, :3].dot(np.diag(signs)) for signs in
                         ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
            index = int(np.argmax([np.trace(reference.T.dot(r)) for r in rotations]))
            self.symmetry_corrections += int(index != 0)
            t[:3, :3] = rotations[index]
            t[:3, 3] = center-t[:3, :3].dot(self.center_object)
        self.samples.append(t); self.stamps.append(stamp); self.centers.append(center)
        self.identity = identity
        return True

    def ready(self, now):
        return (now >= self.start+self.duration and len(self.samples) >= self.minimum_samples
                and self.stamps[0]-self.start <= self.max_age
                and self.start+self.duration-self.stamps[-1] <= self.max_age
                and now-self.stamps[-1] <= self.max_age)

    def diagnostics(self, now):
        first_gap = self.stamps[0]-self.start if self.stamps else None
        last_gap = self.start+self.duration-self.stamps[-1] if self.stamps else None
        latest_age = now-self.stamps[-1] if self.stamps else None
        checks = [('window_elapsed', now >= self.start+self.duration),
                  ('minimum_samples', len(self.samples) >= self.minimum_samples),
                  ('start_coverage', first_gap is not None and first_gap <= self.max_age),
                  ('end_coverage', last_gap is not None and last_gap <= self.max_age),
                  ('latest_sample_fresh', latest_age is not None and latest_age <= self.max_age)]
        def summary(values):
            return dict(count=len(values), min=min(values), max=max(values),
                        mean=float(np.mean(values))) if values else dict(count=0)
        return dict(cycle_start=self.start, window_seconds=self.duration,
                    minimum_samples=self.minimum_samples, max_age=self.max_age,
                    accepted_count=len(self.samples), unique_observed=len(self.observed),
                    first_observation_counts=dict(self.first_observation_counts),
                    repeat_reads=self.repeat_reads, start_gap_seconds=first_gap,
                    end_gap_seconds=last_gap, latest_sample_age_seconds=latest_age,
                    return_latency_seconds=summary(self.return_latencies),
                    first_observation_age_seconds=summary(self.observation_ages),
                    unmet_conditions=[name for name, passed in checks if not passed])

    def mean(self):
        if len(self.samples) < self.minimum_samples:
            raise ValueError('Insufficient independent pose samples')
        q = np.array([quaternion(t[:3, :3]) for t in self.samples])
        result = np.eye(4)
        result[:3, :3] = rotation(np.linalg.eigh(q.T.dot(q))[1][:, -1])
        result[:3, 3] = np.mean(self.centers, axis=0)-result[:3, :3].dot(self.center_object)
        return result
