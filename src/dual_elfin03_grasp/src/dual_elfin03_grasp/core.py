#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Direct conversion of GraspSupervisor and GraspReferenceGenerator blocks."""
from __future__ import absolute_import, division, print_function
import numpy as np


def quintic_scaling(time_value, duration):
    if time_value <= 0.0:
        return 0.0, 0.0
    if time_value >= duration:
        return 1.0, 0.0
    tau = float(time_value) / float(duration)
    return (10*tau**3 - 15*tau**4 + 6*tau**5,
            (30*tau**2 - 60*tau**3 + 30*tau**4) / duration)


def adaptive_identification_enabled(enabled, state, update_during_transport=False):
    """Match MATLAB states 5/6, with an explicit opt-in for state 7.

    The generated Simulink model freezes the identified parameters during
    closed-chain transport.  Hardware experiments may opt in to slow bounded
    updates without changing the default MATLAB/MuJoCo execution path.
    """
    return bool(enabled) and (int(state) in (5, 6) or
                              (int(state) == 7 and bool(update_during_transport)))


class GraspSupervisor(object):
    TARE, SEARCH_BOTH, LEFT_CONTACT, RIGHT_CONTACT = 0, 1, 2, 3
    BOTH_SETTLE, FORCE_RAMP, ADMITTANCE, COMPLETE, FAULT = 4, 5, 6, 7, 99

    def __init__(self, params):
        self.p = params
        self.period = float(params["control_period"])
        self.reset()

    def reset(self):
        self.state = self.TARE
        self.state_time = self.acquire_time = self.force_time = 0.0
        self.stable_time = self.preload = 0.0
        self.force_contact_loss_time = 0.0
        self.fault_reason = ""

    def _fault(self, reason):
        self.state = self.FAULT
        self.fault_reason = str(reason)

    def step(self, enabled, left_contact, right_contact, left_force,
             right_force, takeover_latched, search_finished,
             delta, delta_dot, absolute_error, relative_error,
             tare_ready=None):
        old_state = self.state
        average_force = 0.5 * (left_force + right_force)
        if not enabled:
            self.reset()
        else:
            self.state_time += self.period
        if self.SEARCH_BOTH <= self.state <= self.COMPLETE:
            if (abs(left_force) >= self.p["hard_force_limit"] or
                    abs(right_force) >= self.p["hard_force_limit"]):
                self._fault("hard_force_limit")
        if self.state == self.TARE:
            time_ready = self.state_time >= self.p["tare_duration"]
            transition_ready = time_ready if tare_ready is None else bool(tare_ready)
            if enabled and transition_ready:
                self.state, self.state_time, self.acquire_time = self.SEARCH_BOTH, 0.0, 0.0
        elif self.state == self.SEARCH_BOTH:
            self.acquire_time += self.period
            if left_contact and right_contact:
                self.state = self.BOTH_SETTLE
            elif left_contact:
                self.state = self.LEFT_CONTACT
            elif right_contact:
                self.state = self.RIGHT_CONTACT
            if self.state != self.SEARCH_BOTH:
                self.state_time = 0.0
            if takeover_latched and search_finished and (not left_contact or not right_contact):
                self._fault("search_finished_without_dual_contact")
        elif self.state == self.LEFT_CONTACT:
            self.acquire_time += self.period
            if not left_contact:
                self.state = self.SEARCH_BOTH
            elif right_contact:
                self.state = self.BOTH_SETTLE
            if self.state != self.LEFT_CONTACT:
                self.state_time = 0.0
            if takeover_latched and search_finished and not right_contact:
                self._fault("search_finished_without_right_contact")
        elif self.state == self.RIGHT_CONTACT:
            self.acquire_time += self.period
            if not right_contact:
                self.state = self.SEARCH_BOTH
            elif left_contact:
                self.state = self.BOTH_SETTLE
            if self.state != self.RIGHT_CONTACT:
                self.state_time = 0.0
            if takeover_latched and search_finished and not left_contact:
                self._fault("search_finished_without_left_contact")
        elif self.state == self.BOTH_SETTLE:
            if not left_contact or not right_contact:
                self.state = (self.LEFT_CONTACT if left_contact else
                              self.RIGHT_CONTACT if right_contact else self.SEARCH_BOTH)
                self.state_time = 0.0
            elif self.state_time >= self.p["both_contact_settle_time"]:
                self.preload = average_force
                self.state, self.state_time, self.force_time = self.FORCE_RAMP, 0.0, 0.0
        elif self.state == self.FORCE_RAMP:
            if not left_contact or not right_contact:
                self.force_contact_loss_time += self.period
                if self.force_contact_loss_time >= float(
                        self.p.get("force_contact_recovery_time", 0.0)):
                    self._fault("contact_lost_during_force_ramp")
            else:
                self.force_contact_loss_time = 0.0
                self.force_time += self.period
                if (self.force_time >= self.p["force_ramp_duration"] and
                        abs(average_force-self.p["hold_force"]) <= self.p["force_tolerance"]):
                    self.state, self.state_time, self.stable_time = self.ADMITTANCE, 0.0, 0.0
        elif self.state == self.ADMITTANCE:
            if not left_contact or not right_contact:
                self._fault("contact_lost_during_admittance")
            else:
                stable = (abs(average_force-self.p["hold_force"]) <= self.p["force_tolerance"]
                          and abs(left_force-right_force) <= self.p["force_balance_tolerance"]
                          and abs(delta_dot) <= self.p["delta_velocity_tolerance"]
                          and absolute_error <= self.p["absolute_pose_tolerance"]
                          and relative_error <= self.p["relative_pose_tolerance"])
                self.stable_time = self.stable_time + self.period if stable else 0.0
                if self.stable_time >= self.p["grasp_confirm_time"]:
                    self.state, self.state_time = self.COMPLETE, 0.0
                if (abs(delta) >= 0.99*self.p["delta_max"] and
                        average_force < self.p["hold_force"]-self.p["force_tolerance"]):
                    self._fault("admittance_travel_exhausted")
        elif self.state == self.COMPLETE:
            if not left_contact or not right_contact:
                self._fault("contact_lost_after_grasp_complete")
        else:
            if self.state != self.FAULT:
                self._fault("invalid_supervisor_state")
        force_entry = self.state == self.FORCE_RAMP and old_state != self.FORCE_RAMP
        if self.state in (self.TARE, self.SEARCH_BOTH, self.LEFT_CONTACT, self.RIGHT_CONTACT):
            desired_force = 0.0
        elif self.state == self.BOTH_SETTLE:
            desired_force = average_force
        elif self.state == self.FORCE_RAMP:
            scale, _ = quintic_scaling(self.force_time,
                                       max(self.p["force_ramp_duration"], self.period))
            desired_force = self.preload + scale*(self.p["hold_force"]-self.preload)
        elif self.state in (self.ADMITTANCE, self.COMPLETE):
            desired_force = self.p["hold_force"]
        else:
            desired_force = 0.0
        force_error = abs(average_force-self.p["hold_force"])
        force_within_tolerance = force_error <= self.p["force_tolerance"]
        balance_within_tolerance = (
            abs(left_force-right_force) <= self.p["force_balance_tolerance"])
        velocity_within_tolerance = (
            abs(delta_dot) <= self.p["delta_velocity_tolerance"])
        pose_within_tolerance = (
            absolute_error <= self.p["absolute_pose_tolerance"] and
            relative_error <= self.p["relative_pose_tolerance"])
        return {"state": self.state, "old_state": old_state,
                "force_entry": force_entry,
                "tare_enable": bool(enabled and self.state == self.TARE),
                "desired_force": desired_force, "preload": self.preload,
                "average_force": average_force,
                "stable_time": self.stable_time,
                "force_error": force_error,
                "force_within_tolerance": force_within_tolerance,
                "balance_within_tolerance": balance_within_tolerance,
                "velocity_within_tolerance": velocity_within_tolerance,
                "pose_within_tolerance": pose_within_tolerance,
                "complete": self.state == self.COMPLETE,
                "fault": self.state == self.FAULT,
                "fault_reason": self.fault_reason}


class GraspReferenceGenerator(object):
    def __init__(self, params, left_nominal, right_nominal):
        self.p = params
        self.period = float(params["control_period"])
        self.left_nominal = np.asarray(left_nominal, dtype=float).reshape(4, 4)
        self.right_nominal = np.asarray(right_nominal, dtype=float).reshape(4, 4)
        self.reset()

    def reset(self):
        self.active = False
        self.search_time, self.search_duration, self.balance_offset = 0.0, self.period, 0.0
        self.left_takeover = self.right_takeover = None
        self.left_hold = self.right_hold = None
        self.left_force_origin = self.right_force_origin = None

    @staticmethod
    def _translated(transform, distance):
        output = transform.copy()
        output[:3, 3] += transform[:3, 2] * float(distance)
        return output

    def step(self, active, takeover_entry, state, old_state, force_entry,
             left_actual, right_actual, delta, delta_dot, force_difference):
        zero = np.zeros(6)
        if takeover_entry:
            self.active = True
            self.left_takeover, self.right_takeover = left_actual.copy(), right_actual.copy()
            left_remaining = max(float(np.dot(
                self.left_nominal[:3, 3]-left_actual[:3, 3], left_actual[:3, 2])), 0.0)
            right_remaining = max(float(np.dot(
                self.right_nominal[:3, 3]-right_actual[:3, 3], right_actual[:3, 2])), 0.0)
            left_already_contact = state in (
                GraspSupervisor.LEFT_CONTACT, GraspSupervisor.BOTH_SETTLE,
                GraspSupervisor.FORCE_RAMP, GraspSupervisor.ADMITTANCE,
                GraspSupervisor.COMPLETE)
            right_already_contact = state in (
                GraspSupervisor.RIGHT_CONTACT, GraspSupervisor.BOTH_SETTLE,
                GraspSupervisor.FORCE_RAMP, GraspSupervisor.ADMITTANCE,
                GraspSupervisor.COMPLETE)
            self.left_distance = (0.0 if left_already_contact else
                                  left_remaining + self.p["extra_search_distance"])
            self.right_distance = (0.0 if right_already_contact else
                                   right_remaining + self.p["extra_search_distance"])
            if left_already_contact:
                self.left_hold = left_actual.copy()
            if right_already_contact:
                self.right_hold = right_actual.copy()
            distance = max(self.left_distance, self.right_distance)
            self.search_duration = max(
                1.875*distance/max(self.p["search_velocity_max"], 1.0e-6), self.period)
            self.search_time = 0.0
        if not self.active:
            return left_actual.copy(), right_actual.copy(), zero.copy(), zero.copy(), False
        if state == GraspSupervisor.LEFT_CONTACT and old_state != state:
            self.left_hold = left_actual.copy()
        if state == GraspSupervisor.RIGHT_CONTACT and old_state != state:
            self.right_hold = right_actual.copy()
        if state == GraspSupervisor.BOTH_SETTLE and old_state != state:
            self.left_hold, self.right_hold = left_actual.copy(), right_actual.copy()
        if force_entry:
            self.balance_offset = 0.0
            self.left_force_origin, self.right_force_origin = left_actual.copy(), right_actual.copy()
        if state in (GraspSupervisor.SEARCH_BOTH, GraspSupervisor.LEFT_CONTACT,
                     GraspSupervisor.RIGHT_CONTACT):
            self.search_time += self.period
        scale, scale_dot = quintic_scaling(self.search_time, self.search_duration)
        left_desired = self._translated(self.left_takeover, self.left_distance*scale)
        right_desired = self._translated(self.right_takeover, self.right_distance*scale)
        left_velocity = np.r_[self.left_takeover[:3, 2]*self.left_distance*scale_dot, np.zeros(3)]
        right_velocity = np.r_[self.right_takeover[:3, 2]*self.right_distance*scale_dot, np.zeros(3)]
        if state == GraspSupervisor.LEFT_CONTACT:
            left_desired, left_velocity = self.left_hold.copy(), zero.copy()
        elif state == GraspSupervisor.RIGHT_CONTACT:
            right_desired, right_velocity = self.right_hold.copy(), zero.copy()
        elif state == GraspSupervisor.BOTH_SETTLE:
            left_desired, right_desired = self.left_hold.copy(), self.right_hold.copy()
            left_velocity, right_velocity = zero.copy(), zero.copy()
        elif state in (GraspSupervisor.FORCE_RAMP, GraspSupervisor.ADMITTANCE,
                       GraspSupervisor.COMPLETE):
            balance_rate = (self.p["force_balance_gain"]*force_difference
                            if abs(force_difference) > self.p["force_balance_deadband"] else 0.0)
            previous = self.balance_offset
            balance_limit = min(self.p["balance_max"], max(delta, 0.0))
            self.balance_offset += self.period*np.clip(
                balance_rate, -self.p["balance_velocity_max"], self.p["balance_velocity_max"])
            self.balance_offset = float(np.clip(self.balance_offset, -balance_limit, balance_limit))
            balance_dot = (self.balance_offset-previous)/self.period
            left_close, right_close = 0.5*(delta-self.balance_offset), 0.5*(delta+self.balance_offset)
            left_speed, right_speed = 0.5*(delta_dot-balance_dot), 0.5*(delta_dot+balance_dot)
            left_desired = self._translated(self.left_force_origin, left_close)
            right_desired = self._translated(self.right_force_origin, right_close)
            left_velocity = np.r_[self.left_force_origin[:3, 2]*left_speed, np.zeros(3)]
            right_velocity = np.r_[self.right_force_origin[:3, 2]*right_speed, np.zeros(3)]
        finished = self.search_time >= self.search_duration-0.5*self.period
        if finished and "search_completion_position_tolerance" in self.p:
            tolerance = float(self.p["search_completion_position_tolerance"])
            residuals = []
            if state in (GraspSupervisor.SEARCH_BOTH,
                         GraspSupervisor.RIGHT_CONTACT):
                residuals.append(float(np.linalg.norm(
                    left_desired[:3, 3]-left_actual[:3, 3])))
            if state in (GraspSupervisor.SEARCH_BOTH,
                         GraspSupervisor.LEFT_CONTACT):
                residuals.append(float(np.linalg.norm(
                    right_desired[:3, 3]-right_actual[:3, 3])))
            finished = not residuals or max(residuals) <= tolerance
        return left_desired, right_desired, left_velocity, right_velocity, finished
