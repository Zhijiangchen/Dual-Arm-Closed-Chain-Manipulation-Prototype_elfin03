#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Assemble the MATLAB stage-1 + TARE hold + stage-2 reference."""
from __future__ import absolute_import, division, print_function

import numpy as np


def joint_trajectory_to_reference(message, expected_joint_names):
    """Convert a ROS JointTrajectory result to the controller's NxD arrays."""
    expected = [str(name) for name in expected_joint_names]
    actual = [str(name) for name in message.joint_names]
    if len(actual) != len(set(actual)):
        raise ValueError("online trajectory contains duplicate joint names")
    missing = [name for name in expected if name not in actual]
    extra = [name for name in actual if name not in expected]
    if missing or extra:
        raise ValueError(
            "online trajectory joint mismatch; missing={} extra={}".format(
                missing, extra))
    if len(message.points) < 2:
        raise ValueError("online trajectory must contain at least two points")
    order = [actual.index(name) for name in expected]
    time_values = []
    values = [[], [], []]
    fields = ("positions", "velocities", "accelerations")
    for point in message.points:
        time_values.append(float(point.time_from_start.to_sec()))
        for destination, field in zip(values, fields):
            row = np.asarray(getattr(point, field), dtype=float).reshape(-1)
            if row.size != len(actual):
                raise ValueError(
                    "online trajectory {} must contain {} values per point"
                    .format(field, len(actual)))
            destination.append(row[order])
    reference = (np.asarray(time_values, dtype=float),) + tuple(
        np.asarray(value, dtype=float) for value in values)
    return _validated(reference, "online trajectory")


def _validated(reference, name):
    time_values, q, dq, ddq = reference
    time_values = np.asarray(time_values, dtype=float).reshape(-1)
    q = np.asarray(q, dtype=float)
    dq = np.asarray(dq, dtype=float)
    ddq = np.asarray(ddq, dtype=float)
    if (time_values.size < 2 or abs(time_values[0]) > 1.0e-12
            or np.any(np.diff(time_values) <= 0.0)):
        raise ValueError("{} time must start at zero and increase".format(name))
    expected = (time_values.size, 12)
    if q.shape != expected or dq.shape != expected or ddq.shape != expected:
        raise ValueError("{} q/dq/ddq must be N x 12".format(name))
    if not all(np.all(np.isfinite(value)) for value in
               (time_values, q, dq, ddq)):
        raise ValueError("{} contains NaN/Inf".format(name))
    return time_values, q, dq, ddq


def retime_reference(reference, speed_scale, name="reference"):
    """Retain path/control period while scaling execution derivatives."""
    time_values, q, dq, ddq = _validated(reference, name)
    scale = float(speed_scale)
    if not np.isfinite(scale) or scale <= 0.0 or scale > 1.0:
        raise ValueError("speed_scale must be finite and in (0, 1]")
    if abs(scale-1.0) <= 1.0e-15:
        return time_values.copy(), q.copy(), dq.copy(), ddq.copy()
    period = float(np.median(np.diff(time_values)))
    duration = float(time_values[-1])/scale
    count = max(1, int(np.ceil(duration/period-1.0e-12)))
    output_time = np.arange(count+1, dtype=float)*period
    source_time = np.minimum(output_time*scale, time_values[-1])

    def interpolate(values):
        result = np.empty((output_time.size, values.shape[1]), dtype=float)
        for index in range(values.shape[1]):
            result[:, index] = np.interp(
                source_time, time_values, values[:, index])
        return result

    return (output_time, interpolate(q), interpolate(dq)*scale,
            interpolate(ddq)*scale*scale)


def retime_reference_to_velocity_limits(
        reference, velocity_limits, velocity_scale, name="reference"):
    """Apply the minimum uniform time stretch required by hardware limits."""
    time_values, q, dq, ddq = _validated(reference, name)
    limits = np.asarray(velocity_limits, dtype=float).reshape(-1)
    scale = float(velocity_scale)
    if (limits.size != q.shape[1] or np.any(~np.isfinite(limits))
            or np.any(limits <= 0.0)):
        raise ValueError("velocity_limits must match positive joint limits")
    if not np.isfinite(scale) or scale <= 0.0 or scale > 1.0:
        raise ValueError("velocity_scale must be finite and in (0, 1]")
    ratio = float(np.max(np.abs(dq)/(limits.reshape(1, -1)*scale)))
    factor = max(1.0, ratio)
    return retime_reference(
        (time_values, q, dq, ddq), 1.0/factor, name), factor


def assemble_stage12_reference(stage1, stage2, tare_duration,
                               join_tolerances):
    """Return one fixed-grid reference without changing either trajectory."""
    t1, q1, dq1, ddq1 = _validated(stage1, "stage1")
    t2, q2, dq2, ddq2 = _validated(stage2, "stage2")
    dt1 = float(np.median(np.diff(t1)))
    dt2 = float(np.median(np.diff(t2)))
    if abs(dt1-dt2) > 1.0e-12:
        raise ValueError("stage1 and stage2 sample periods differ")
    tolerances = np.asarray(join_tolerances, dtype=float).reshape(3)
    errors = np.asarray([
        np.max(np.abs(q1[-1]-q2[0])),
        np.max(np.abs(dq1[-1]-dq2[0])),
        np.max(np.abs(ddq1[-1]-ddq2[0]))])
    if np.any(errors > tolerances):
        raise ValueError("PreGrasp q/dq/ddq discontinuity: {}".format(
            errors.tolist()))
    hold_samples = int(round(float(tare_duration)/dt1))
    if hold_samples < 0 or abs(hold_samples*dt1-float(tare_duration)) > 1.0e-10:
        raise ValueError("tare_duration must be a non-negative sample multiple")
    hold_time = t1[-1] + np.arange(1, hold_samples+1)*dt1
    stage2_start = t1[-1] + hold_samples*dt1
    time_values = np.r_[t1, hold_time, stage2_start+t2[1:]]
    q = np.vstack((q1, np.tile(q1[-1], (hold_samples, 1)), q2[1:]))
    dq = np.vstack((dq1, np.zeros((hold_samples, 12)), dq2[1:]))
    ddq = np.vstack((ddq1, np.zeros((hold_samples, 12)), ddq2[1:]))
    return time_values, q, dq, ddq
