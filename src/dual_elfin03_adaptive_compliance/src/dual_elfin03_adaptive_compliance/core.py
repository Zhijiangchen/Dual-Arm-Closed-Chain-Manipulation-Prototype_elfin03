#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Direct conversion of the Simulink grasp FT/admittance MATLAB blocks."""
from __future__ import absolute_import, division, print_function

import numpy as np
from itertools import product


def _clip(value, lower, upper):
    return min(float(upper), max(float(lower), float(value)))


class FTPreprocessor(object):
    """FTPreprocess_l/r: static tare, bias removal and first-order LPF."""

    def __init__(self, alpha_force, normal_axis, force_sign):
        self.alpha = float(alpha_force)
        self.axis = np.asarray(normal_axis, dtype=float).reshape(3)
        self.sign = float(force_sign)
        self.reset()

    def reset(self):
        self.count = 0.0
        self.sum_bias = np.zeros(6)
        self.bias = np.zeros(6)
        self.filtered = np.zeros(6)

    def step(self, raw_wrench, tare_enable=False, reset=False):
        raw = np.asarray(raw_wrench, dtype=float).reshape(6)
        if not np.all(np.isfinite(raw)):
            raise ValueError("raw wrench contains NaN/Inf")
        if reset:
            self.reset()
        if tare_enable:
            self.count += 1.0
            self.sum_bias += raw
            self.bias = self.sum_bias / max(self.count, 1.0)
            return np.zeros(6), 0.0
        self.filtered = ((1.0 - self.alpha) * (raw - self.bias)
                         + self.alpha * self.filtered)
        normal_force = self.sign * float(np.dot(self.axis, self.filtered[:3]))
        return self.filtered.copy(), normal_force


class ContactDetector(object):
    """ContactDetector_l/r with the original on/off hysteresis and dwell."""

    def __init__(self, touch_on, touch_off, confirm_time, lost_time, period):
        self.touch_on = float(touch_on)
        self.touch_off = float(touch_off)
        self.on_samples = max(1, int(round(float(confirm_time) / period)))
        self.off_samples = max(1, int(round(float(lost_time) / period)))
        self.reset()

    def reset(self):
        self.contact = False
        self.on_count = 0
        self.off_count = 0

    def step(self, normal_force, enabled, reset=False):
        if reset:
            self.reset()
        if not enabled:
            return self.contact
        if not self.contact:
            self.on_count = self.on_count + 1 if normal_force >= self.touch_on else 0
            if self.on_count >= self.on_samples:
                self.contact = True
                self.on_count = 0
                self.off_count = 0
        else:
            self.off_count = self.off_count + 1 if normal_force <= self.touch_off else 0
            if self.off_count >= self.off_samples:
                self.contact = False
                self.on_count = 0
                self.off_count = 0
        return self.contact


class GraspAdmittance(object):
    """GraspAdmittance block, including measured-force-rate damping."""

    def __init__(self, period, alpha_force_dot, force_rate_gain,
                 virtual_stiffness, displacement_max, velocity_max,
                 settling_force_band=0.0, settling_velocity_gain=0.0,
                 settling_hold_duration=0.0):
        self.period = float(period)
        self.alpha = float(alpha_force_dot)
        self.force_rate_gain = float(force_rate_gain)
        self.virtual_stiffness = float(virtual_stiffness)
        self.displacement_max = float(displacement_max)
        self.velocity_max = float(velocity_max)
        self.settling_force_band = float(settling_force_band)
        self.settling_velocity_gain = float(settling_velocity_gain)
        self.settling_hold_duration = float(settling_hold_duration)
        self.reset(0.0)

    def reset(self, measured_force=0.0):
        self.x = 0.0
        self.v = 0.0
        self.force_previous = float(measured_force)
        self.force_rate_filtered = 0.0
        self.settling_hold = False
        self.settling_hold_elapsed = 0.0

    def step(self, enabled, entry, desired_force, measured_force, mass, damping,
             settling=False):
        measured_force = float(measured_force)
        if entry:
            self.reset(measured_force)
        if not enabled:
            self.force_previous = measured_force
            self.force_rate_filtered = 0.0
            self.settling_hold = False
            self.settling_hold_elapsed = 0.0
            return self.x, 0.0, 0.0
        velocity_previous = self.v
        raw_rate = (measured_force - self.force_previous) / self.period
        self.force_previous = measured_force
        self.force_rate_filtered = ((1.0 - self.alpha) * raw_rate
                                    + self.alpha * self.force_rate_filtered)
        acceleration = (((float(desired_force) - measured_force)
                         - self.force_rate_gain * self.force_rate_filtered
                         - float(damping) * self.v
                         - self.virtual_stiffness * self.x) / float(mass))
        force_error = abs(float(desired_force) - measured_force)
        if not settling:
            self.settling_hold = False
            self.settling_hold_elapsed = 0.0
        elif self.settling_hold:
            self.settling_hold_elapsed += self.period
            if (self.settling_hold_elapsed >= self.settling_hold_duration
                    and force_error > self.settling_force_band):
                self.settling_hold = False
                self.settling_hold_elapsed = 0.0
        elif (self.settling_hold_duration > 0.0
              and force_error <= self.settling_force_band):
            self.settling_hold = True
            self.settling_hold_elapsed = self.period

        velocity_limit = self.velocity_max
        if self.settling_hold:
            velocity_limit = 0.0
        elif settling and self.settling_velocity_gain > 0.0:
            force_error_outside_band = max(
                force_error - self.settling_force_band, 0.0)
            velocity_limit = min(
                velocity_limit,
                self.settling_velocity_gain * force_error_outside_band)
        self.v = _clip(self.v + self.period * acceleration,
                       -velocity_limit, velocity_limit)
        self.x += self.period * self.v
        if self.x >= self.displacement_max:
            self.x = self.displacement_max
            if self.v > 0.0:
                self.v = 0.0
        elif self.x <= 0.0:
            self.x = 0.0
            if self.v < 0.0:
                self.v = 0.0
        return self.x, self.v, (self.v - velocity_previous) / self.period


class AdaptiveAdmittanceIdentifier(object):
    """AdaptiveAdmittanceParameters: bounded ridge fit of [Me, Be, Ke]."""

    def __init__(self, params):
        self.p = params
        self.size = int(params["window_size"])
        self.reset()

    def reset(self):
        self.phi = np.zeros((self.size, 3))
        self.y = np.zeros(self.size)
        self.index = 0
        self.count = 0
        self.update_count = 0
        self.theta = np.asarray([
            _clip(self.p["initial_environment_mass"],
                  self.p["environment_mass_min"],
                  self.p["environment_mass_max"]),
            self.p["initial_environment_damping"],
            self.p["initial_environment_stiffness"]], dtype=float)
        self.mass = float(self.p["mass_initial"])
        self.damping = float(self.p["damping_initial"])
        self.acceleration_filtered = 0.0

    @staticmethod
    def _bounded_ridge(phi, y, prior, rho, lower, upper):
        dimension = int(phi.shape[1])
        hessian = np.dot(phi.T, phi) + float(rho) * np.eye(dimension)
        rhs = np.dot(phi.T, y) + float(rho) * prior
        candidates = []
        try:
            candidates.append(np.linalg.solve(
                hessian + 5.0e-11*np.eye(dimension), rhs))
        except np.linalg.LinAlgError:
            pass
        # Enumerate the box-constrained active sets.  dimension is two for
        # the MATLAB rank-deficient fallback and three for the complete
        # [Me, Be, Ke] model, so this remains a small deterministic solve.
        for state in product((-1, 0, 1), repeat=dimension):
            fixed = [index for index, value in enumerate(state) if value]
            free = [index for index, value in enumerate(state) if not value]
            item = np.zeros(dimension)
            for index in fixed:
                item[index] = lower[index] if state[index] < 0 else upper[index]
            if free:
                free_hessian = hessian[np.ix_(free, free)]
                free_rhs = rhs[free]
                if fixed:
                    free_rhs = free_rhs - np.dot(
                        hessian[np.ix_(free, fixed)], item[fixed])
                try:
                    item[free] = np.linalg.solve(
                        free_hessian + 5.0e-11*np.eye(len(free)), free_rhs)
                except np.linalg.LinAlgError:
                    continue
            candidates.append(item)
        feasible = [np.minimum(upper, np.maximum(lower, item)) for item in candidates]
        def cost(item):
            residual = np.dot(phi, item) - y
            return float(np.dot(residual, residual)
                         + rho * np.dot(item-prior, item-prior))
        return min(feasible, key=cost)

    def step(self, enabled, reset, displacement, velocity, acceleration,
             measured_force, preload):
        if reset:
            self.reset()
        alpha = np.exp(-2.0*np.pi
                       * float(self.p["identification_acceleration_cutoff_hz"])
                       * float(self.p["control_period"]))
        self.acceleration_filtered = (
            (1.0-alpha)*float(acceleration)
            + alpha*self.acceleration_filtered)
        if enabled:
            if (abs(displacement) > self.p["identification_displacement_threshold"]
                    or abs(velocity) > self.p["identification_velocity_threshold"]):
                self.phi[self.index] = [
                    self.acceleration_filtered, velocity, displacement]
                self.y[self.index] = float(measured_force) - float(preload)
                self.index = (self.index + 1) % self.size
                self.count = min(self.count + 1, self.size)
            self.update_count += 1
            if (self.update_count >= int(self.p["update_decimation"])
                    and self.count >= int(self.p["minimum_samples"])):
                self.update_count = 0
                phi = self.phi[:self.count]
                y = self.y[:self.count]
                lower = np.asarray([self.p["environment_mass_min"],
                                    self.p["environment_damping_min"],
                                    self.p["environment_stiffness_min"]])
                upper = np.asarray([self.p["environment_mass_max"],
                                    self.p["environment_damping_max"],
                                    self.p["environment_stiffness_max"]])
                scales = np.asarray([10.0, 1000.0, 10000.0])
                scaled_phi = phi*scales
                information = np.dot(scaled_phi.T, scaled_phi)/float(self.count)
                diagonal = np.sqrt(np.maximum(np.diag(information), 1.0e-12))
                correlation = information/np.outer(diagonal, diagonal)
                mass_observable = (information[0, 0] >= 1.0e-4
                                   and np.linalg.det(correlation) >= 1.0e-4)
                if mass_observable:
                    scaled_theta = self._bounded_ridge(
                        scaled_phi, y, self.theta/scales, self.p["ridge"],
                        lower/scales, upper/scales)
                    self.theta = scaled_theta*scales
                else:
                    # MATLAB keeps Me at its previous estimate whenever the
                    # acceleration regressor is not independently observable.
                    reduced_y = y-self.theta[0]*phi[:, 0]
                    self.theta[1:] = self._bounded_ridge(
                        phi[:, 1:], reduced_y, self.theta[1:], self.p["ridge"],
                        lower[1:], upper[1:])
                desired_mass = _clip(
                    self.theta[2] / self.p["natural_frequency"]**2
                    - self.theta[0], self.p["mass_min"], self.p["mass_max"])
                desired_damping = (2.0*self.p["damping_ratio"]
                                   * self.p["natural_frequency"]
                                   * (desired_mass+self.theta[0])
                                   - self.theta[1])
                desired_damping = _clip(
                    desired_damping, self.p["damping_min"], self.p["damping_max"])
                beta = float(self.p["parameter_filter_gain"])
                self.mass = (1.0-beta)*self.mass + beta*desired_mass
                self.damping = (1.0-beta)*self.damping + beta*desired_damping
        return self.mass, self.damping, self.theta.copy()
