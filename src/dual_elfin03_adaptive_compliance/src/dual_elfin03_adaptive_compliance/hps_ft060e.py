#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One-to-one numerical conversion of HPS-FT060E TimeSync Calibrated V5."""
from __future__ import absolute_import, division, print_function

import math
import numpy as np


class LatestSampleMailbox(object):
    """Capacity-one, overwrite-on-arrival mailbox for control-rate sampling."""
    def __init__(self, width):
        self.width = int(width)
        self.reset()

    def reset(self):
        self.value = None
        self.receive_time = None
        self.last_source_time = None
        self.generation = 0
        self.consumed_generation = 0

    def update(self, value, source_time, receive_time):
        value = np.asarray(value, dtype=float).reshape(self.width)
        source_time = float(source_time)
        receive_time = float(receive_time)
        if (not np.all(np.isfinite(value)) or not np.isfinite(source_time)
                or not np.isfinite(receive_time)):
            raise ValueError("mailbox value and timestamps must be finite")
        # A zero ROS stamp means "unspecified". In that case arrival order is
        # authoritative. For stamped data, never replace a newer frame with an
        # older one that arrived late from a transport backlog.
        if (source_time > 0.0 and self.last_source_time is not None
                and source_time < self.last_source_time):
            return False
        self.value = value.copy()
        self.receive_time = receive_time
        if source_time > 0.0:
            self.last_source_time = source_time
        self.generation += 1
        return True

    def consume(self):
        if self.value is None:
            return None, None, False
        is_new = self.generation != self.consumed_generation
        self.consumed_generation = self.generation
        return self.value.copy(), self.receive_time, is_new


class HPSFT060EProcessor(object):
    """Kalman TARE, frozen bias, calibration and causal LPF for one sensor."""
    def __init__(self, force_sign, cutoff_hz, normal_axis, gravity_wrench,
                 calibration, calibration_offset, tare_duration=20.0,
                 minimum_tare_samples=200, stale_timeout=0.05,
                 tare_stability_rate_limits=None,
                 tare_stability_hold_time=0.0):
        self.force_sign = float(force_sign)
        self.cutoff_hz = max(float(cutoff_hz), 0.0)
        self.normal_axis = np.asarray(normal_axis, dtype=float).reshape(3)
        self.gravity = np.asarray(gravity_wrench, dtype=float).reshape(6)
        self.calibration = np.asarray(calibration, dtype=float).reshape(6, 6)
        self.calibration_offset = np.asarray(calibration_offset, dtype=float).reshape(6)
        self.tare_duration = max(float(tare_duration), 1.0e-6)
        self.minimum_tare_samples = int(minimum_tare_samples)
        self.stale_timeout = float(stale_timeout)
        if tare_stability_rate_limits is None:
            tare_stability_rate_limits = np.ones(6)*float("inf")
        self.tare_stability_rate_limits = np.asarray(
            tare_stability_rate_limits, dtype=float).reshape(6)
        self.tare_stability_hold_time = max(
            float(tare_stability_hold_time), 0.0)
        if np.any(self.tare_stability_rate_limits <= 0.0):
            raise ValueError("tare stability rate limits must be positive")
        self.last_reset = False
        self._initialize_states()

    def _initialize_states(self):
        self.x_hat = np.zeros((2, 6))
        self.p11 = np.r_[np.ones(3)*0.25**2, np.ones(3)*0.02**2]
        self.p12 = np.zeros(6)
        self.p22 = np.r_[np.ones(3)*0.02**2, np.ones(3)*0.002**2]
        self.r_measurement = np.r_[np.ones(3)*0.05**2, np.ones(3)*0.001**2]
        self.previous_measurement = np.zeros(6)
        self.has_previous_measurement = False
        self.last_time = 0.0
        self.time_initialized = False
        self.time_monotonic = True
        self.tare_started = False
        self.tare_start_time = 0.0
        self.tare_elapsed = 0.0
        self.valid_tare_count = 0
        self.bias_frozen = np.zeros(6)
        self.rate_diagnostic_frozen = np.zeros(6)
        self.filtered = np.zeros(6)
        self.filter_initialized = False
        self.tare_finished = False
        self.tare_stable_elapsed = 0.0
        self.stale_time = 0.0

    def reset(self):
        self._initialize_states()
        self.last_reset = False

    @property
    def bias_output(self):
        return self.bias_frozen if self.tare_finished else self.x_hat[0]

    @property
    def rate_output(self):
        return self.rate_diagnostic_frozen if self.tare_finished else self.x_hat[1]

    def _outputs(self, wrench, normal_force, valid):
        return (np.asarray(wrench, dtype=float).reshape(6).copy(),
                float(normal_force), self.bias_output.copy(), self.rate_output.copy(),
                np.sqrt(np.maximum(self.r_measurement, 0.0)),
                bool(self.tare_finished), bool(valid),
                min(self.tare_elapsed/self.tare_duration, 1.0),
                float(self.tare_elapsed))

    def step(self, raw_wrench, mode, reset, valid_sample, time_now):
        raw = np.asarray(raw_wrench, dtype=float).reshape(6)
        if not np.all(np.isfinite(raw)) or not np.isfinite(float(time_now)):
            raise ValueError("wrench and time must be finite")
        reset_now = bool(reset) and not self.last_reset
        self.last_reset = bool(reset)
        if reset_now:
            self._initialize_states()
            self.last_reset = bool(reset)

        time_now = float(time_now)
        if not self.time_initialized:
            dt = 0.0
            self.last_time = time_now
            self.time_initialized = True
        else:
            raw_dt = time_now-self.last_time
            if raw_dt < 0.0:
                dt = 0.0
                self.time_monotonic = False
            else:
                dt = raw_dt
            self.last_time = time_now
        if valid_sample:
            self.stale_time = 0.0
        else:
            self.stale_time += dt
        no_gravity = raw-self.gravity

        if int(mode) == 0:
            if not self.tare_started:
                self.tare_started = True
                self.tare_start_time = time_now
                self.tare_elapsed = 0.0
            else:
                self.tare_elapsed = max(time_now-self.tare_start_time, 0.0)
            if dt > 0.0:
                for index in range(6):
                    if index < 3:
                        sigma_bias, sigma_rate = 2.0e-4, 5.0e-4
                    else:
                        sigma_bias, sigma_rate = 2.0e-5, 5.0e-5
                    bias = self.x_hat[0, index]+dt*self.x_hat[1, index]
                    rate = self.x_hat[1, index]
                    p11 = (self.p11[index]+2.0*dt*self.p12[index]
                           +dt*dt*self.p22[index]+sigma_bias**2*dt)
                    p12 = self.p12[index]+dt*self.p22[index]
                    p22 = self.p22[index]+sigma_rate**2*dt
                    self.x_hat[:, index] = [bias, rate]
                    self.p11[index] = max(p11, 1.0e-18)
                    self.p12[index] = p12
                    self.p22[index] = max(p22, 1.0e-18)
            if valid_sample:
                self.valid_tare_count += 1
                if not self.has_previous_measurement:
                    # Anchor the Kalman state to the first stationary sample.
                    # A different fixed sensor/tool orientation can create a
                    # large valid static wrench. The innovation gate protects
                    # later updates; it must not reject this initial baseline.
                    self.x_hat[0, :] = no_gravity
                    self.x_hat[1, :] = 0.0
                else:
                    difference = no_gravity-self.previous_measurement
                    for index in range(6):
                        instant = 0.5*difference[index]**2
                        if index < 3:
                            floor, ceiling = 0.002**2, 0.20**2
                        else:
                            floor, ceiling = 2.0e-5**2, 0.01**2
                        instant = min(max(instant, floor), ceiling)
                        self.r_measurement[index] = (
                            0.995*self.r_measurement[index]+0.005*instant)
                self.previous_measurement = no_gravity.copy()
                self.has_previous_measurement = True
                for index in range(6):
                    innovation = no_gravity[index]-self.x_hat[0, index]
                    innovation_variance = max(
                        self.p11[index]+self.r_measurement[index], 1.0e-18)
                    gain_bias = self.p11[index]/innovation_variance
                    gain_rate = self.p12[index]/innovation_variance
                    if index < 3:
                        absolute_gate, max_rate = 2.0, 0.05
                    else:
                        absolute_gate, max_rate = 0.20, 0.01
                    gate = max(6.0*math.sqrt(innovation_variance), absolute_gate)
                    if abs(innovation) <= gate:
                        old_p11, old_p12 = self.p11[index], self.p12[index]
                        old_p22 = self.p22[index]
                        self.x_hat[0, index] += gain_bias*innovation
                        self.x_hat[1, index] += gain_rate*innovation
                        self.p11[index] = max((1.0-gain_bias)*old_p11, 1.0e-18)
                        self.p12[index] = (1.0-gain_bias)*old_p12
                        self.p22[index] = max(old_p22-gain_rate*old_p12, 1.0e-18)
                    self.x_hat[1, index] = min(
                        max(self.x_hat[1, index], -max_rate), max_rate)
                if np.all(np.abs(self.x_hat[1]) <=
                          self.tare_stability_rate_limits):
                    self.tare_stable_elapsed += dt
                else:
                    self.tare_stable_elapsed = 0.0
            if (not self.tare_finished
                    and self.tare_elapsed >= self.tare_duration
                    and self.valid_tare_count >= self.minimum_tare_samples
                    and self.tare_stable_elapsed >= self.tare_stability_hold_time
                    and self.time_monotonic):
                self.bias_frozen = self.x_hat[0].copy()
                self.rate_diagnostic_frozen = self.x_hat[1].copy()
                self.x_hat[1, :] = 0.0
                self.filtered[:] = 0.0
                self.filter_initialized = True
                self.tare_finished = True
            return self._outputs(np.zeros(6), 0.0, False)

        if not self.tare_finished:
            return self._outputs(np.zeros(6), 0.0, False)
        if not valid_sample:
            normal = self.force_sign*float(np.dot(self.normal_axis, self.filtered[:3]))
            return self._outputs(
                self.filtered, normal, self.stale_time <= self.stale_timeout)
        corrected = no_gravity-self.bias_frozen
        calibrated = np.dot(self.calibration, corrected)+self.calibration_offset
        alpha = (math.exp(-2.0*math.pi*self.cutoff_hz*dt)
                 if self.cutoff_hz > 0.0 and dt > 0.0 else 0.0)
        if not self.filter_initialized:
            self.filtered = calibrated
            self.filter_initialized = True
        else:
            self.filtered = alpha*self.filtered+(1.0-alpha)*calibrated
        normal = self.force_sign*float(np.dot(self.normal_axis, self.filtered[:3]))
        return self._outputs(
            self.filtered, normal, self.stale_time <= self.stale_timeout)
