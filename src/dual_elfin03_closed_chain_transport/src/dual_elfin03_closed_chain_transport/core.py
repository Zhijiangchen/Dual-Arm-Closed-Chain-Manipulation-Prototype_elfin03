#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Direct numerical translation of the Simulink Close_chain_transport subsystem."""
from __future__ import absolute_import, division, print_function

import numpy as np


def _vector(value, size, name):
    result = np.asarray(value, dtype=float).reshape(-1)
    if result.size != size or not np.all(np.isfinite(result)):
        raise ValueError("{} must contain {} finite values".format(name, size))
    return result


def quintic_local(time_value, duration):
    time_value, duration = float(time_value), float(duration)
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be finite and positive")
    if time_value <= 0.0:
        return 0.0, 0.0, 0.0
    if time_value >= duration:
        return 1.0, 0.0, 0.0
    tau = time_value/duration
    return (10.0*tau**3-15.0*tau**4+6.0*tau**5,
            (30.0*tau**2-60.0*tau**3+30.0*tau**4)/duration,
            (60.0*tau-180.0*tau**2+120.0*tau**3)/duration**2)


def activation_scale(time_value, duration):
    """Zero-slope transport takeover used only when a ramp is configured."""
    if float(duration) <= 0.0:
        return 1.0
    return quintic_local(time_value, duration)[0]


class ObjectQuinticReference(object):
    """ObjectQuinticReference plus the segment-time calculation from init."""
    def __init__(self, delta_columns, requested_times, max_speed, max_acceleration,
                 loop=False, cycle_count=1):
        delta = np.asarray(delta_columns, dtype=float)
        if (delta.ndim != 2 or delta.shape[0] != 3 or delta.shape[1] < 1
                or not np.all(np.isfinite(delta))):
            raise ValueError("delta_columns must be a finite 3xN matrix")
        self.delta = delta.copy()
        self.segment_count = int(delta.shape[1])
        requested = _vector(requested_times, self.segment_count, "requested_times")
        self.loop = bool(loop)
        if isinstance(cycle_count, bool) or int(cycle_count) != cycle_count or cycle_count < 1:
            raise ValueError('transport cycle_count must be a positive integer')
        self.cycle_count = int(cycle_count)
        if self.loop and self.cycle_count != 1:
            raise ValueError('infinite loop and finite cycle_count cannot be combined')
        if (self.loop or self.cycle_count > 1) and np.linalg.norm(np.sum(self.delta, axis=1)) > 1.0e-9:
            raise ValueError("a looping transport path must have zero net displacement")
        distance = np.sqrt(np.sum(self.delta*self.delta, axis=0))
        from_speed = 1.875*distance/float(max_speed)
        from_acceleration = np.sqrt(5.773503*distance/float(max_acceleration))
        self.segment_times = np.maximum(requested, np.maximum(from_speed, from_acceleration))
        if np.any(self.segment_times <= 0.0) or not np.all(np.isfinite(self.segment_times)):
            raise ValueError("transport segment times must be finite and positive")
        self.duration = float(np.sum(self.segment_times))
        self.end_times = np.cumsum(self.segment_times)
        self.base = np.zeros((3, self.segment_count))
        if self.segment_count > 1:
            self.base[:, 1:] = np.cumsum(self.delta[:, :-1], axis=1)

    def step(self, time_value, initial_object_pose):
        pose = np.asarray(initial_object_pose, dtype=float).reshape(4, 4).copy()
        twist, acceleration = np.zeros(6), np.zeros(6)
        time_value = max(float(time_value), 0.0)
        finished = bool(time_value >= self.duration*self.cycle_count) and not self.loop
        if self.loop or (self.cycle_count > 1 and not finished):
            local_cycle_time = time_value % self.duration
        else:
            local_cycle_time = self.duration if finished else min(time_value, self.duration)
        index = int(np.searchsorted(self.end_times, local_cycle_time, side="right"))
        index = min(index, self.segment_count-1)
        segment_start = 0.0 if index == 0 else self.end_times[index-1]
        local_time = local_cycle_time-segment_start
        scale, velocity, accel = quintic_local(local_time, self.segment_times[index])
        pose[:3, 3] += self.base[:, index]+scale*self.delta[:, index]
        twist[:3] = velocity*self.delta[:, index]
        acceleration[:3] = accel*self.delta[:, index]
        return pose, twist, acceleration, finished


class RelativeAccelerationEstimator(object):
    def __init__(self, period, alpha):
        self.period, self.alpha = float(period), float(alpha)
        self.previous, self.filtered = np.zeros(6), np.zeros(6)

    def step(self, desired_twist, enabled, entry):
        desired_twist = _vector(desired_twist, 6, "desired_twist")
        if entry or not enabled:
            self.previous = desired_twist.copy(); self.filtered[:] = 0.0
        else:
            raw = (desired_twist-self.previous)/self.period
            self.previous = desired_twist.copy()
            self.filtered = self.alpha*self.filtered+(1.0-self.alpha)*raw
        return self.filtered.copy()


class JdotQdotEstimator(object):
    def __init__(self, period, alpha):
        self.period, self.alpha = float(period), float(alpha)
        self.ja_previous = np.zeros((6, 12)); self.jr_previous = np.zeros((6, 12))
        self.ja_filtered = np.zeros(6); self.jr_filtered = np.zeros(6)

    def step(self, ja, jr, dq, enabled, entry,
             sample_period=None, update=True):
        ja = np.asarray(ja, dtype=float).reshape(6, 12)
        jr = np.asarray(jr, dtype=float).reshape(6, 12)
        dq = _vector(dq, 12, "dq")
        if entry or not enabled:
            self.ja_previous = ja.copy(); self.jr_previous = jr.copy()
            self.ja_filtered[:] = 0.0; self.jr_filtered[:] = 0.0
        elif update:
            period = self.period if sample_period is None else float(sample_period)
            if not np.isfinite(period) or period <= 0.0:
                raise ValueError("sample_period must be finite and positive")
            # self.alpha is the pole for self.period.  Preserve the same
            # continuous cutoff when hardware feedback arrives at a slower,
            # nonuniform period instead of treating every timer callback as a
            # fresh 1 ms Simulink plant sample.
            alpha = self.alpha**(period/self.period)
            raw_a = np.dot((ja-self.ja_previous)/period, dq)
            raw_r = np.dot((jr-self.jr_previous)/period, dq)
            self.ja_previous = ja.copy(); self.jr_previous = jr.copy()
            self.ja_filtered = alpha*self.ja_filtered+(1.0-alpha)*raw_a
            self.jr_filtered = alpha*self.jr_filtered+(1.0-alpha)*raw_r
        return self.ja_filtered.copy(), self.jr_filtered.copy()


class ClosedChainTransportCoordinator(object):
    """Relative constraint, absolute left-master task, then joint-limit null task."""
    def __init__(self, kpr, kvr, lambda_relative, kpa, kva, lambda_absolute,
                 null_gain, null_damping):
        self.kpr = np.asarray(kpr, dtype=float).reshape(6, 6)
        self.kvr = np.asarray(kvr, dtype=float).reshape(6, 6)
        self.lambda_relative = float(lambda_relative)
        self.kpa = np.asarray(kpa, dtype=float).reshape(6, 6)
        self.kva = np.asarray(kva, dtype=float).reshape(6, 6)
        self.lambda_absolute = float(lambda_absolute)
        self.null_gain, self.null_damping = float(null_gain), float(null_damping)

    @staticmethod
    def _dls(jacobian, damping):
        normal = np.dot(jacobian, jacobian.T)+damping*damping*np.eye(6)
        return np.dot(jacobian.T, np.linalg.solve(normal, np.eye(6)))

    def step(self, enabled, jr, ja, er, ea, vr, vr_desired, ar_desired,
             va, va_desired, aa_desired, djr_qdot, dja_qdot,
             q, dq, q_min, q_max):
        zeros = np.zeros(12)
        if not enabled:
            return zeros, zeros.copy(), zeros.copy(), 0.0, 0.0
        jr = np.asarray(jr, dtype=float).reshape(6, 12)
        ja = np.asarray(ja, dtype=float).reshape(6, 12)
        er, ea = _vector(er, 6, "er"), _vector(ea, 6, "ea")
        vr, vr_desired = _vector(vr, 6, "vr"), _vector(vr_desired, 6, "vr_desired")
        ar_desired = _vector(ar_desired, 6, "ar_desired")
        va, va_desired = _vector(va, 6, "va"), _vector(va_desired, 6, "va_desired")
        aa_desired = _vector(aa_desired, 6, "aa_desired")
        djr_qdot, dja_qdot = _vector(djr_qdot, 6, "djr_qdot"), _vector(dja_qdot, 6, "dja_qdot")
        q, dq = _vector(q, 12, "q"), _vector(dq, 12, "dq")
        q_min, q_max = _vector(q_min, 12, "q_min"), _vector(q_max, 12, "q_max")

        ar_command = ar_desired-np.dot(self.kvr, vr-vr_desired)-np.dot(self.kpr, er)
        jr_sharp = self._dls(jr, self.lambda_relative)
        ddq1 = np.dot(jr_sharp, ar_command-djr_qdot)
        nr = np.eye(12)-np.dot(jr_sharp, jr)

        aa_command = aa_desired-np.dot(self.kva, va-va_desired)-np.dot(self.kpa, ea)
        j2 = np.dot(ja, nr)
        j2_sharp = self._dls(j2, self.lambda_absolute)
        ddq2 = ddq1+np.dot(nr, np.dot(j2_sharp, aa_command-dja_qdot-np.dot(ja, ddq1)))

        midpoint, half_range = 0.5*(q_min+q_max), np.maximum(0.5*(q_max-q_min), 1.0e-6)
        null_command = (-self.null_gain*(q-midpoint)/np.square(half_range)
                        -self.null_damping*dq)
        n2 = np.dot(nr, np.eye(12)-np.dot(j2_sharp, j2))
        result = ddq2+np.dot(n2, null_command)
        relative_residual = np.linalg.norm(np.dot(jr, result)+djr_qdot-ar_desired)
        absolute_residual = np.linalg.norm(np.dot(ja, result)+dja_qdot-aa_desired)
        return result, ddq1, ddq2, float(relative_residual), float(absolute_residual)


class TransportStateIntegrator(object):
    def __init__(self, period, q_min, q_max, velocity_limits, acceleration_limits,
                 stop_on_joint_limit=False):
        self.period = float(period)
        self.q_min, self.q_max = _vector(q_min, 12, "q_min"), _vector(q_max, 12, "q_max")
        self.velocity_limits = _vector(velocity_limits, 12, "velocity_limits")
        self.acceleration_limits = _vector(acceleration_limits, 12, "acceleration_limits")
        self.q_integrated, self.dq_integrated = None, None
        self.stop_on_joint_limit = bool(stop_on_joint_limit)

    def _check_limits(self, q, label):
        if not self.stop_on_joint_limit: return
        q = _vector(q, 12, label)
        bad = np.flatnonzero((q <= self.q_min) | (q >= self.q_max))
        if bad.size:
            raise ValueError('Transport joint limit: %s indices_1based=%s q_deg=%s; refusing clipped transport' %
                             (label, (bad+1).tolist(), np.degrees(q).tolist()))

    def step(self, ddq_raw, q_measured, dq_measured, q_before, dq_before,
             ddq_before, enabled, entry):
        q_before, dq_before = _vector(q_before, 12, "q_before"), _vector(dq_before, 12, "dq_before")
        ddq_before = _vector(ddq_before, 12, "ddq_before")
        if enabled:
            self._check_limits(q_measured, 'measured')
        if self.q_integrated is None or not enabled or entry:
            if enabled: self._check_limits(q_before, 'entry_command')
            self.q_integrated, self.dq_integrated = q_before.copy(), dq_before.copy()
            return self.q_integrated.copy(), self.dq_integrated.copy(), ddq_before.copy(), False
        request = _vector(ddq_raw, 12, "ddq_raw")
        active = False
        ratio = float(np.max(np.abs(request)/self.acceleration_limits))
        if ratio > 1.0:
            request /= ratio; active = True
        old_velocity = self.dq_integrated.copy()
        new_velocity = old_velocity+self.period*request
        ratio = float(np.max(np.abs(new_velocity)/self.velocity_limits))
        if ratio > 1.0:
            new_velocity /= ratio; active = True
        new_position = self.q_integrated+0.5*self.period*(old_velocity+new_velocity)
        self._check_limits(new_position, 'proposed_command')
        for index in range(12):
            if new_position[index] > self.q_max[index]:
                new_position[index] = self.q_max[index]
                if new_velocity[index] > 0.0: new_velocity[index] = 0.0
                active = True
            elif new_position[index] < self.q_min[index]:
                new_position[index] = self.q_min[index]
                if new_velocity[index] < 0.0: new_velocity[index] = 0.0
                active = True
        effective = (new_velocity-old_velocity)/self.period
        self.q_integrated, self.dq_integrated = new_position, new_velocity
        return new_position.copy(), new_velocity.copy(), effective, active
