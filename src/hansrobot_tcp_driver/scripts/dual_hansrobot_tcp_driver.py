#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Dual Elfin03 TCP boundary for position/velocity reference execution.

The MATLAB planning and adaptive-admittance layers remain the source of
q/dq references.  The two HansRobot controllers expose PushServoJ, so this
node performs only the required hardware-boundary conversion from a fixed
12-joint ROS contract in radians to two six-joint position streams in degrees.
"""
from __future__ import absolute_import, division, print_function

import math
import threading
import time

import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from hansrobot_tcp_driver.dual_tcp_core import (
    DelayedCommandHistory, DualArmCommandBuffer, command_in_joint_order,
    finite_difference_velocity, limit_position_step, maximum_joint_error,
    retime_trajectory_to_velocity_limits, run_parallel_pair, split_dual_arm)
from CPS import CPSClient


class RobotSide(object):
    def __init__(self, name, config, position_only_feedback=True):
        self.name = str(name)
        self.ip = str(config["robot_ip"])
        self.joint_names = [str(value) for value in config["joint_names"]]
        if len(self.joint_names) != 6:
            raise ValueError("{} joint_names must contain six names".format(name))
        # The CPS protocol is request/reply and every call blocks.  A separate
        # read-only socket prevents ReadActACS from delaying PushServoJ.
        self.client = CPSClient(self.ip)
        self.feedback_client = CPSClient(self.ip)
        self.lock = threading.Lock()
        self.feedback_lock = threading.Lock()
        self.position_only_feedback = bool(position_only_feedback)
        self.previous_feedback_q = None
        self.previous_feedback_stamp = None
        self.servo_started = False

    @staticmethod
    def _check(response, operation):
        if response is None or not response or str(response[0]) != "0":
            raise RuntimeError("{} failed: {}".format(operation, response))
        return response

    def startup(self):
        with self.lock:
            self._check(self.client.HRIF_Connect2Box(), "Connect2Box")
            self._check(self.client.HRIF_Electrify(), "Electrify")
            self._check(
                self.client.HRIF_Connect2Controller(), "Connect2Controller")
            self._check(self.client.HRIF_GrpEnable(), "GrpEnable")

    def read_state(self):
        with self.feedback_lock:
            q_raw = self._check(
                self.feedback_client.HRIF_ReadActJointPos(), "ReadActJointPos")
            dq_raw = (None if self.position_only_feedback else self._check(
                self.feedback_client.HRIF_ReadActJointVel(),
                "ReadActJointVel"))
        if len(q_raw) < 7 or (dq_raw is not None and len(dq_raw) < 7):
            raise RuntimeError("{} returned incomplete joint state".format(
                self.name))
        q = [math.radians(float(value)) for value in q_raw[1:7]]
        stamp = time.time()
        if dq_raw is None:
            if self.previous_feedback_q is None:
                dq = [0.0] * 6
            else:
                dq = finite_difference_velocity(
                    self.previous_feedback_q, q,
                    max(stamp-self.previous_feedback_stamp, 1.0e-6))
            self.previous_feedback_q = list(q)
            self.previous_feedback_stamp = stamp
        else:
            dq = [math.radians(float(value)) for value in dq_raw[1:7]]
        return q, dq

    def _controller_diagnostics_locked(self):
        """Best-effort snapshot used when a motion command is refused."""
        diagnostics = {}
        for name, operation in (
                ("fsm", self.client.HRIF_ReadCurFSM),
                ("robot_state", self.client.HRIF_ReadRobotState),
                ("axis_errors", self.client.HRIF_ReadAxisErrorCode)):
            try:
                diagnostics[name] = operation()
            except Exception as error:
                diagnostics[name] = "unavailable: {}".format(error)
        return diagnostics

    def start_servo(self, hold_q, servo_time, lookahead_time,
                    ready_timeout, retry_period):
        hold_degrees = [math.degrees(value) for value in hold_q]
        with self.lock:
            self._check(
                self.client.HRIF_StartServo(servo_time, lookahead_time),
                "StartServo")
        deadline = time.time() + ready_timeout
        last_response = None
        while not rospy.is_shutdown():
            with self.lock:
                last_response = self.client.HRIF_PushServoJ(hold_degrees)
            if last_response and str(last_response[0]) == "0":
                self.servo_started = True
                return
            if (not last_response or str(last_response[0]) != "40014"
                    or time.time() >= deadline):
                with self.lock:
                    diagnostics = self._controller_diagnostics_locked()
                raise RuntimeError(
                    "{} servo handshake failed: {}; controller={}".format(
                        self.name, last_response, diagnostics))
            time.sleep(retry_period)

    def push_position(self, q):
        with self.lock:
            response = self.client.HRIF_PushServoJ(
                [math.degrees(value) for value in q])
            if response is None or not response or str(response[0]) != "0":
                diagnostics = self._controller_diagnostics_locked()
                raise RuntimeError(
                    "{} PushServoJ failed: {}; controller={}".format(
                        self.name, response, diagnostics))

    def stop(self):
        if not self.servo_started:
            return
        try:
            with self.lock:
                self.client.HRIF_GrpStop()
        finally:
            self.servo_started = False


class DualHansRobotTcpDriver(object):
    def __init__(self):
        prefix = "~driver"
        config = rospy.get_param(prefix)
        position_only_feedback = bool(config.get(
            "position_only_feedback", True))
        self.left = RobotSide(
            "left", config["left"], position_only_feedback)
        self.right = RobotSide(
            "right", config["right"], position_only_feedback)
        self.joint_names = self.left.joint_names + self.right.joint_names
        if len(set(self.joint_names)) != 12:
            raise ValueError("dual-arm joint names must be unique")

        self.period = float(config["servo_period"])
        watchdog = config["timing_watchdog"]
        self.overrun_limit = self.period*float(watchdog["overrun_factor"])
        self.maximum_consecutive_overruns = int(
            watchdog["maximum_consecutive_overruns"])
        if int(config["tcp_port"]) != 10003 or int(config["xmlrpc_port"]) != 20000:
            raise ValueError("the supplied CPS SDK requires ports 10003 and 20000")
        self.servo_time = float(config["sdk_servo_time"])
        self.lookahead_time = float(config["sdk_lookahead_time"])
        self.ready_timeout = float(config["servo_ready_timeout"])
        self.retry_period = float(config["servo_ready_retry_period"])
        self.streaming_timeout = float(config["streaming_reference_timeout"])
        self.feedback_timeout = float(config.get("feedback_timeout", 0.15))
        self.start_tolerance = float(config["start_position_tolerance"])
        self.maximum_following_error = float(config["maximum_following_error"])
        self.goal_position_tolerance = float(
            config["goal_position_tolerance"])
        self.velocity_scale = float(config["velocity_scale"])
        self.velocity_limits = [float(value) for value in
                                config["velocity_limits"]]
        self.lower_limits = [math.radians(float(value)) for value in
                             config["joint_lower_limits_deg"]]
        self.upper_limits = [math.radians(float(value)) for value in
                             config["joint_upper_limits_deg"]]
        if len(self.velocity_limits) != 12:
            raise ValueError("velocity_limits must contain 12 values")
        if len(self.lower_limits) != 12 or len(self.upper_limits) != 12:
            raise ValueError("joint position limits must contain 12 values")
        if (self.period <= 0.0 or self.servo_time <= 0.0
                or self.lookahead_time <= 0.0):
            raise ValueError(
                "servo_period, sdk_servo_time and sdk_lookahead_time "
                "must be positive")
        if abs(self.servo_time-self.period) > 1.0e-12:
            raise ValueError(
                "sdk_servo_time must equal the physical PushServoJ period")
        if self.lookahead_time > self.period+1.0e-12:
            raise ValueError(
                "sdk_lookahead_time must not exceed one PushServoJ period")
        if self.velocity_scale <= 0.0 or self.velocity_scale > 1.0:
            raise ValueError("velocity_scale must be in (0, 1]")
        if any(value <= 0.0 for value in self.velocity_limits):
            raise ValueError("all velocity limits must be positive")
        if any(lower >= upper for lower, upper in zip(
                self.lower_limits, self.upper_limits)):
            raise ValueError("every lower joint limit must be below its upper limit")
        if (self.streaming_timeout <= 0.0 or self.feedback_timeout <= 0.0
                or self.start_tolerance < 0.0
                or self.maximum_following_error <= 0.0
                or self.goal_position_tolerance <= 0.0):
            raise ValueError("timeouts/tolerances are invalid")
        if self.streaming_timeout < 2.0*self.period:
            raise ValueError(
                "streaming_reference_timeout must cover at least two servo periods")
        if self.feedback_timeout < 3.0*self.period:
            raise ValueError(
                "feedback_timeout must cover at least three servo periods")
        overrun_factor = float(watchdog["overrun_factor"])
        if (math.isnan(overrun_factor) or math.isinf(overrun_factor)
                or overrun_factor < 1.0
                or self.maximum_consecutive_overruns < 1):
            raise ValueError(
                "timing_watchdog requires overrun_factor >= 1 and a positive count")

        self.command_output_enabled = bool(
            rospy.get_param("~command_output_enabled", False))
        self.auto_startup = bool(config["auto_startup"])
        self.buffer = DualArmCommandBuffer(12)
        self.buffer_lock = threading.Lock()
        self.measured_q = None
        self.measured_dq = None
        self.measured_stamp = None
        self.state_lock = threading.Lock()
        self.last_command_q = None
        self.sessions_started = False
        self.command_history = DelayedCommandHistory(12)
        self.last_cycle_stamp = None
        self.consecutive_cycle_overruns = 0
        self.trajectory_complete_announced = False

        self.state_publisher = rospy.Publisher(
            str(config["joint_state_topic"]), JointState, queue_size=1)
        self.trajectory_complete_publisher = rospy.Publisher(
            str(config["trajectory_complete_topic"]), Bool,
            queue_size=1, latch=True)
        self.streaming_ready_publisher = rospy.Publisher(
            str(config["streaming_ready_topic"]), Bool,
            queue_size=1, latch=True)
        self.trajectory_complete_publisher.publish(Bool(data=False))
        self.streaming_ready_publisher.publish(Bool(data=False))
        self.trajectory_subscriber = rospy.Subscriber(
            str(config["planned_trajectory_topic"]), JointTrajectory,
            self._trajectory_callback, queue_size=1)
        self.streaming_subscriber = rospy.Subscriber(
            str(config["streaming_reference_topic"]), JointTrajectoryPoint,
            self._streaming_callback, queue_size=1)

        rospy.loginfo(
            "dual Elfin03 TCP driver: left=%s right=%s output=%s scale=%.3f "
            "ServoJ period=%.3f s lookahead=%.3f s",
            self.left.ip, self.right.ip, self.command_output_enabled,
            self.velocity_scale, self.servo_time, self.lookahead_time)
        if self.auto_startup:
            rospy.logwarn("auto_startup enabled for both physical robots")
            self.left.startup()
            self.right.startup()
        self.feedback_thread = threading.Thread(target=self._feedback_loop)
        self.feedback_thread.daemon = True
        self.feedback_thread.start()
        rospy.on_shutdown(self.shutdown)

    def _state_snapshot(self):
        with self.state_lock:
            if self.measured_q is None:
                return None
            return (list(self.measured_q), list(self.measured_dq),
                    float(self.measured_stamp))

    def _feedback_loop(self):
        rate = rospy.Rate(1.0 / self.period)
        last_stamp = None
        while not rospy.is_shutdown():
            cycle_stamp = rospy.Time.now().to_sec()
            try:
                left_state, right_state = run_parallel_pair(
                    self.left.read_state, self.right.read_state)
                q = left_state[0] + right_state[0]
                dq = left_state[1] + right_state[1]
                stamp = rospy.Time.now().to_sec()
                with self.state_lock:
                    self.measured_q = q
                    self.measured_dq = dq
                    self.measured_stamp = stamp
                self._publish_state(q, dq)
                if last_stamp is not None and stamp-last_stamp > 1.5*self.period:
                    rospy.logwarn_throttle(
                        2.0,
                        "dual TCP feedback overrun: %.4f s "
                        "(configured %.4f s)", stamp-last_stamp, self.period)
                last_stamp = stamp
            except Exception as error:
                rospy.logerr_throttle(
                    2.0, "dual TCP feedback failed: %s", error)
            elapsed = rospy.Time.now().to_sec()-cycle_stamp
            if elapsed < self.period:
                rate.sleep()

    def _trajectory_callback(self, message):
        if not message.points:
            rospy.logwarn("rejecting empty dual-arm trajectory")
            return
        try:
            converted = []
            for point in message.points:
                q = command_in_joint_order(
                    message.joint_names, point.positions, self.joint_names)
                if len(point.velocities) == len(message.joint_names):
                    dq = command_in_joint_order(
                        message.joint_names, point.velocities,
                        self.joint_names)
                elif not point.velocities:
                    dq = [0.0] * 12
                else:
                    raise ValueError(
                        "trajectory velocity vector has invalid length")
                converted.append((point.time_from_start.to_sec(), q, dq))
            snapshot = self._state_snapshot()
            if snapshot is None:
                raise ValueError("joint feedback is not ready")
            start_error = max(abs(a - b) for a, b in zip(
                converted[0][1], snapshot[0]))
            if start_error > self.start_tolerance:
                raise ValueError(
                    "trajectory start differs from measured q by {:.6f} rad"
                    .format(start_error))
            converted, time_scale = retime_trajectory_to_velocity_limits(
                converted, self.velocity_limits, self.velocity_scale)
            with self.buffer_lock:
                self.buffer.set_trajectory(
                    converted, rospy.Time.now().to_sec())
            self.trajectory_complete_announced = False
            self.trajectory_complete_publisher.publish(Bool(data=False))
            rospy.loginfo(
                "accepted dual-arm trajectory: %d points %.3f s "
                "(hardware time scale %.3f)",
                len(converted), converted[-1][0], time_scale)
        except Exception as error:
            rospy.logerr("rejected dual-arm trajectory: %s", error)

    def _streaming_callback(self, point):
        try:
            if len(point.positions) != 12:
                raise ValueError(
                    "streaming reference must contain 12 positions")
            dq = (list(point.velocities) if len(point.velocities) == 12
                  else [0.0] * 12)
            snapshot = self._state_snapshot()
            if snapshot is None:
                raise ValueError("joint feedback is not ready")
            if not self.sessions_started:
                start_error = max(abs(float(a) - b) for a, b in zip(
                    point.positions, snapshot[0]))
                if start_error > self.start_tolerance:
                    raise ValueError(
                        "streaming start differs from measured q by {:.6f} rad"
                        .format(start_error))
            with self.buffer_lock:
                self.buffer.set_streaming(
                    point.positions, dq, rospy.Time.now().to_sec())
        except Exception as error:
            rospy.logerr("rejected streaming reference: %s", error)

    def _publish_state(self, q, dq):
        message = JointState()
        message.header.stamp = rospy.Time.now()
        message.name = list(self.joint_names)
        message.position = list(q)
        message.velocity = list(dq)
        message.effort = [0.0] * 12
        self.state_publisher.publish(message)

    def _start_sessions(self, measured_q):
        left_q, right_q = split_dual_arm(measured_q)
        started = []
        try:
            self.left.start_servo(
                left_q, self.servo_time, self.lookahead_time,
                self.ready_timeout, self.retry_period)
            started.append(self.left)
            self.right.start_servo(
                right_q, self.servo_time, self.lookahead_time,
                self.ready_timeout, self.retry_period)
            started.append(self.right)
        except Exception:
            for side in started:
                side.stop()
            raise
        self.last_command_q = list(measured_q)
        self.sessions_started = True
        now = rospy.Time.now().to_sec()
        self.command_history.reset(now, measured_q)
        # Start the trajectory clock only after both ServoJ handshakes finish;
        # network/session setup time must not consume planned motion time.
        with self.buffer_lock:
            if self.buffer.trajectory is not None:
                self.buffer.trajectory_start = now
        self.streaming_ready_publisher.publish(Bool(data=True))
        rospy.loginfo("dual-arm ServoJ sessions ready; streaming clock may start")

    def step(self):
        cycle_stamp = rospy.Time.now().to_sec()
        if self.last_cycle_stamp is not None:
            cycle_dt = cycle_stamp - self.last_cycle_stamp
            if cycle_dt > self.overrun_limit:
                self.consecutive_cycle_overruns += 1
                rospy.logwarn_throttle(
                    2.0,
                    "dual TCP cycle overrun: %.4f s (configured %.4f s, "
                    "consecutive %d/%d)",
                    cycle_dt, self.period,
                    self.consecutive_cycle_overruns,
                    self.maximum_consecutive_overruns)
            else:
                self.consecutive_cycle_overruns = 0
        self.last_cycle_stamp = cycle_stamp
        if (self.consecutive_cycle_overruns
                >= self.maximum_consecutive_overruns):
            raise RuntimeError(
                "{} consecutive PushServoJ cycle overruns violated the "
                "50 Hz streaming contract".format(
                    self.consecutive_cycle_overruns))

        snapshot = self._state_snapshot()
        if snapshot is None:
            return
        measured_q, measured_dq, measured_stamp = snapshot
        if cycle_stamp-measured_stamp > self.feedback_timeout:
            raise RuntimeError(
                "joint feedback is stale by {:.4f} s".format(
                    cycle_stamp-measured_stamp))

        if not self.command_output_enabled:
            return
        if self.sessions_started:
            delayed_command = self.command_history.reference(
                cycle_stamp, self.lookahead_time)
            following_error, error_index = maximum_joint_error(
                measured_q, delayed_command)
            if following_error > self.maximum_following_error:
                side = "left" if error_index < 6 else "right"
                raise RuntimeError(
                    "{} {} following error {:.6f} rad ({:.3f} deg) "
                    "exceeds {:.6f} rad; measured={:.6f} delayed_ref={:.6f}"
                    .format(
                        side, self.joint_names[error_index],
                        following_error, math.degrees(following_error),
                        self.maximum_following_error,
                        measured_q[error_index],
                        delayed_command[error_index]))
            self.command_history.trim(cycle_stamp, self.lookahead_time)
        with self.buffer_lock:
            q_target, _, source = self.buffer.command(
                rospy.Time.now().to_sec(), self.streaming_timeout,
                measured_q)
        if source == "hold" and not self.sessions_started:
            return
        if not self.sessions_started:
            self._start_sessions(measured_q)
            with self.buffer_lock:
                q_target, _, source = self.buffer.command(
                    rospy.Time.now().to_sec(), self.streaming_timeout,
                    measured_q)
        q_command = limit_position_step(
            self.last_command_q, q_target, self.velocity_limits,
            self.period, self.velocity_scale)
        for index, value in enumerate(q_command):
            if value < self.lower_limits[index] or value > self.upper_limits[index]:
                raise RuntimeError(
                    "joint {} command {:.6f} outside limits".format(
                        self.joint_names[index], value))
        left_command, right_command = split_dual_arm(q_command)
        try:
            run_parallel_pair(
                lambda: self.left.push_position(left_command),
                lambda: self.right.push_position(right_command))
        except Exception:
            self.left.stop()
            self.right.stop()
            self.sessions_started = False
            self.streaming_ready_publisher.publish(Bool(data=False))
            raise
        self.last_command_q = q_command
        command_stamp = rospy.Time.now().to_sec()
        if (self.command_history.samples and
                command_stamp <= self.command_history.samples[-1][0]):
            command_stamp = self.command_history.samples[-1][0] + 1.0e-9
        self.command_history.append(command_stamp, q_command)

        if source == "trajectory_hold" and not self.trajectory_complete_announced:
            goal_error, _ = maximum_joint_error(
                measured_q, q_target)
            if goal_error <= self.goal_position_tolerance:
                self.trajectory_complete_announced = True
                self.trajectory_complete_publisher.publish(Bool(data=True))
                rospy.loginfo(
                    "physical trajectory complete: maximum error %.6f rad; "
                    "left_q_deg=%s right_q_deg=%s",
                    goal_error,
                    [round(math.degrees(value), 6)
                     for value in measured_q[:6]],
                    [round(math.degrees(value), 6)
                     for value in measured_q[6:]],
                )

    def run(self):
        rate = rospy.Rate(1.0 / self.period)
        while not rospy.is_shutdown():
            try:
                self.step()
            except Exception as error:
                rospy.logerr_throttle(2.0, "dual TCP cycle failed: %s", error)
                if self.sessions_started:
                    self.left.stop()
                    self.right.stop()
                    self.sessions_started = False
                    self.streaming_ready_publisher.publish(Bool(data=False))
            rate.sleep()

    def shutdown(self):
        try:
            self.streaming_ready_publisher.publish(Bool(data=False))
        except rospy.ROSException:
            pass
        self.left.stop()
        self.right.stop()


if __name__ == "__main__":
    rospy.init_node("dual_hansrobot_tcp_driver")
    DualHansRobotTcpDriver().run()
