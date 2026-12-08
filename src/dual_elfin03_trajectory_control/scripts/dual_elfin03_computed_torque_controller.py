#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ROS1 FollowJointTrajectory server for the original computed-torque law."""
from __future__ import absolute_import, division, print_function

import threading
import actionlib
import numpy as np
import pinocchio as pin
import rospy

from control_msgs.msg import (FollowJointTrajectoryAction,
                              FollowJointTrajectoryFeedback,
                              FollowJointTrajectoryResult)
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from dual_elfin03_planner import dual_arm_efin3_config
from dual_elfin03_trajectory_control.computed_torque import (
    ComputedTorqueParameters, compute_computed_torque,
    interpolate_reference, validate_trajectory)


def _vector_param(name):
    value = np.asarray(rospy.get_param(name), dtype=float).reshape(-1)
    if value.size != 12 or not np.all(np.isfinite(value)):
        raise ValueError("{} must contain 12 finite values.".format(name))
    return value


class DualElfin03ComputedTorqueController(object):
    def __init__(self):
        prefix = "/controller"
        if not bool(rospy.get_param(prefix + "/enabled", True)):
            raise RuntimeError("controller.enabled is false")
        self.joint_names = [str(value) for value in rospy.get_param(
            prefix + "/joint_names")]
        if len(self.joint_names) != 12 or len(set(self.joint_names)) != 12:
            raise ValueError("controller.joint_names must contain 12 unique names")
        self.control_period = float(rospy.get_param(prefix + "/control_period"))
        self.state_timeout = float(rospy.get_param(prefix + "/state_timeout"))
        self.final_hold_time = float(rospy.get_param(prefix + "/final_hold_time"))
        self.start_tolerance = float(rospy.get_param(
            prefix + "/start_position_warning_tolerance"))
        self.reject_start_mismatch = bool(rospy.get_param(
            prefix + "/reject_start_mismatch"))
        self.goal_position_tolerance = float(rospy.get_param(
            prefix + "/goal_position_tolerance"))
        self.goal_velocity_tolerance = float(rospy.get_param(
            prefix + "/goal_velocity_tolerance"))
        self.command_output_enabled = bool(rospy.get_param(
            prefix + "/command_output_enabled"))
        self.accept_planned_trajectory_topic = bool(rospy.get_param(
            prefix + "/accept_planned_trajectory_topic", True))
        self.idle_hold_enabled = bool(rospy.get_param(
            prefix + "/idle_hold_enabled", True))
        self.accept_streaming_reference = bool(rospy.get_param(
            prefix + "/accept_streaming_reference", True))
        self.streaming_reference_timeout = float(rospy.get_param(
            prefix + "/streaming_reference_timeout", 0.020))
        if self.control_period <= 0.0 or self.state_timeout <= 0.0:
            raise ValueError("control_period and state_timeout must be positive")
        if self.streaming_reference_timeout < 2.0*self.control_period:
            raise ValueError(
                "streaming_reference_timeout must cover at least two control periods")
        if self.state_timeout < 3.0*self.control_period:
            raise ValueError(
                "state_timeout must cover at least three control periods")
        self.parameters = ComputedTorqueParameters(
            _vector_param(prefix + "/wn"), _vector_param(prefix + "/zeta"),
            _vector_param(prefix + "/torque_min"),
            _vector_param(prefix + "/torque_max"))
        self.velocity_limits = _vector_param(prefix + "/velocity_limits")

        planner_config = str(rospy.get_param(
            prefix + "/planner_config_file", "")).strip() or None
        urdf_file = str(rospy.get_param(prefix + "/urdf_file", "")).strip() or None
        self.cfg = dual_arm_efin3_config(
            mounting_mode="table", base_xyz_world=[0.0, 0.0, 0.0],
            base_rpy_world=[0.0, 0.0, 0.0], yaml_path=planner_config,
            urdf_path=urdf_file, load_robot_model=True)
        if list(self.cfg.jointNames) != self.joint_names:
            raise ValueError("controller and planner joint order differ")
        self.model = self.cfg.robot.model
        self.data = self.model.createData()
        self._lock = threading.Lock()
        self._latest_q = None
        self._latest_dq = None
        self._latest_stamp = None
        self._hold_q = None
        self._idle_delayed_q = None
        self._idle_delayed_dq = None
        self._stream_reference = None
        self._stream_reference_stamp = None
        self._execution_lock = threading.Lock()

        self.command_publisher = rospy.Publisher(
            str(rospy.get_param(prefix + "/torque_command_topic")),
            Float64MultiArray, queue_size=1)
        self.state_subscriber = rospy.Subscriber(
            str(rospy.get_param(prefix + "/joint_state_topic")), JointState,
            self._joint_state_callback, queue_size=1, tcp_nodelay=True)
        self.trajectory_subscriber = None
        if self.accept_planned_trajectory_topic:
            self.trajectory_subscriber = rospy.Subscriber(
                str(rospy.get_param(prefix + "/planned_trajectory_topic")),
                JointTrajectory, self._planned_trajectory_callback,
                queue_size=1, tcp_nodelay=True)
        self.streaming_subscriber = None
        if self.accept_streaming_reference:
            self.streaming_subscriber = rospy.Subscriber(
                str(rospy.get_param(prefix + "/streaming_reference_topic")),
                JointTrajectoryPoint, self._streaming_reference_callback,
                queue_size=1, tcp_nodelay=True)
        self.server = actionlib.SimpleActionServer(
            str(rospy.get_param(prefix + "/action_name")),
            FollowJointTrajectoryAction, execute_cb=self._execute,
            auto_start=False)
        self.server.start()
        self._idle_thread = threading.Thread(target=self._idle_hold_loop)
        self._idle_thread.daemon = True
        self._idle_thread.start()
        rospy.loginfo("computed-torque controller %.1f Hz; torque output=%s",
                      1.0 / self.control_period, self.command_output_enabled)

    def _planned_trajectory_callback(self, trajectory):
        """Execute the planner's existing JointTrajectory topic unchanged."""
        if not self._acquire_execution():
            rospy.logwarn("discarding planned trajectory: controller is busy")
            return
        worker = threading.Thread(
            target=self._run_topic_trajectory, args=(trajectory,))
        worker.daemon = True
        worker.start()

    def _acquire_execution(self):
        """Let a trajectory pass a brief idle-hold control computation."""
        deadline = rospy.Time.now() + rospy.Duration.from_sec(
            max(0.05, 2.0 * self.control_period))
        while not rospy.is_shutdown() and rospy.Time.now() < deadline:
            if self._execution_lock.acquire(False):
                return True
            rospy.sleep(min(0.001, self.control_period))
        return False

    def _run_topic_trajectory(self, trajectory):
        try:
            self._run_trajectory(trajectory, action_mode=False)
        finally:
            self._capture_hold_state()
            self._execution_lock.release()

    def _joint_state_callback(self, message):
        if len(message.name) != len(message.position) or len(message.name) < 12:
            return
        indices = {str(name): index for index, name in enumerate(message.name)}
        if any(name not in indices for name in self.joint_names):
            return
        if len(message.velocity) != len(message.name):
            return  # The Simulink law uses measured dq; do not invent it.
        q = np.asarray([message.position[indices[name]] for name in self.joint_names])
        dq = np.asarray([message.velocity[indices[name]] for name in self.joint_names])
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(dq)):
            return
        stamp = message.header.stamp
        if stamp == rospy.Time():
            stamp = rospy.Time.now()
        with self._lock:
            self._latest_q, self._latest_dq, self._latest_stamp = q, dq, stamp
            if self._hold_q is None:
                # The real robot's measured startup pose (or MuJoCo initial_q)
                # is the hold reference; it is never assumed to be all zero.
                self._hold_q = q.copy()
                self._idle_delayed_q = q.copy()
                self._idle_delayed_dq = dq.copy()

    def _streaming_reference_callback(self, point):
        """Accept the grasp layer's online q/dq/ddq reference.

        The computed-torque law remains unchanged.  This only replaces the
        former Simulink signal wire between the grasp reference generator and
        the already verified low-level controller.
        """
        if (len(point.positions) != 12 or len(point.velocities) != 12
                or len(point.accelerations) != 12):
            rospy.logerr_throttle(
                1.0, "streaming reference requires 12 q/dq/ddq values")
            return
        values = np.asarray(
            list(point.positions) + list(point.velocities)
            + list(point.accelerations), dtype=float)
        if not np.all(np.isfinite(values)):
            rospy.logerr_throttle(1.0, "streaming reference contains NaN/Inf")
            return
        with self._lock:
            self._stream_reference = (
                values[0:12].copy(), values[12:24].copy(),
                values[24:36].copy())
            self._stream_reference_stamp = rospy.Time.now()

    def _state(self):
        with self._lock:
            if self._latest_q is None:
                return None
            return self._latest_q.copy(), self._latest_dq.copy(), self._latest_stamp

    def _publish_torque(self, torque):
        if self.command_output_enabled and not rospy.is_shutdown():
            message = Float64MultiArray(data=[float(value) for value in torque])
            try:
                self.command_publisher.publish(message)
            except rospy.ROSException as exception:
                # roslaunch may close publishers between the shutdown check
                # and publish().  The publisher cannot recover after it is
                # closed, so terminate this publish attempt without killing
                # the idle-hold thread during roslaunch shutdown.
                if not rospy.is_shutdown():
                    rospy.logwarn_throttle(
                        1.0, "torque publisher is closed: %s", exception)

    def _capture_hold_state(self):
        state = self._state()
        if state is None:
            return
        q, dq, _ = state
        with self._lock:
            self._hold_q = q.copy()
            self._idle_delayed_q = q.copy()
            self._idle_delayed_dq = dq.copy()

    def _dynamics_torque(self, delayed_q, delayed_dq, desired_q,
                         desired_dq, desired_ddq):
        mass = np.asarray(pin.crba(
            self.model, self.data, delayed_q), dtype=float)
        mass = np.triu(mass) + np.triu(mass, 1).T
        nonlinear = np.asarray(pin.nonLinearEffects(
            self.model, self.data, delayed_q, delayed_dq), dtype=float)
        torque, _ = compute_computed_torque(
            mass, nonlinear, delayed_q, delayed_dq,
            desired_q, desired_dq, desired_ddq, self.parameters)
        return torque

    def _idle_hold_loop(self):
        """Keep the measured pose with the unchanged computed-torque law."""
        rate = rospy.Rate(1.0 / self.control_period)
        zeros = np.zeros(12)
        while not rospy.is_shutdown():
            if (self.idle_hold_enabled
                    and self._execution_lock.acquire(False)):
                try:
                    state = self._state()
                    with self._lock:
                        hold_q = (None if self._hold_q is None
                                  else self._hold_q.copy())
                        delayed_q = (None if self._idle_delayed_q is None
                                     else self._idle_delayed_q.copy())
                        delayed_dq = (None if self._idle_delayed_dq is None
                                     else self._idle_delayed_dq.copy())
                        stream = (None if self._stream_reference is None
                                  else tuple(value.copy() for value in
                                             self._stream_reference))
                        stream_stamp = self._stream_reference_stamp
                    if state is not None and hold_q is not None:
                        current_q, current_dq, stamp = state
                        if ((rospy.Time.now() - stamp).to_sec()
                                <= self.state_timeout):
                            stream_fresh = (
                                stream is not None and stream_stamp is not None
                                and (rospy.Time.now() - stream_stamp).to_sec()
                                <= self.streaming_reference_timeout)
                            desired = stream if stream_fresh else (
                                hold_q, zeros, zeros)
                            torque = self._dynamics_torque(
                                delayed_q, delayed_dq,
                                desired[0], desired[1], desired[2])
                            self._publish_torque(torque)
                            # Preserve the Simulink Unit Delay update order.
                            with self._lock:
                                self._idle_delayed_q = current_q.copy()
                                self._idle_delayed_dq = current_dq.copy()
                finally:
                    self._execution_lock.release()
            rate.sleep()

    def _stop(self):
        self._publish_torque(np.zeros(12))

    def _trajectory_arrays(self, trajectory):
        if list(trajectory.joint_names) != self.joint_names:
            raise ValueError("trajectory joint_names must exactly match controller order")
        count = len(trajectory.points)
        if count < 1:
            raise ValueError("trajectory contains no points")
        time_values = np.zeros(count)
        q, dq, ddq = (np.zeros((count, 12)) for _ in range(3))
        for index, point in enumerate(trajectory.points):
            time_values[index] = point.time_from_start.to_sec()
            if (len(point.positions) != 12 or len(point.velocities) != 12
                    or len(point.accelerations) != 12):
                raise ValueError("every point requires 12 q/dq/ddq values")
            q[index], dq[index], ddq[index] = (
                point.positions, point.velocities, point.accelerations)
        return validate_trajectory(time_values, q, dq, ddq)

    def _abort(self, code, text):
        self._stop()
        result = FollowJointTrajectoryResult(
            error_code=int(code), error_string=str(text))
        self.server.set_aborted(result, str(text))

    def _execute(self, goal):
        if not self._acquire_execution():
            text = "controller is already executing a trajectory"
            result = FollowJointTrajectoryResult(
                error_code=FollowJointTrajectoryResult.INVALID_GOAL,
                error_string=text)
            # Reject only this action goal; do not zero torque and disturb the
            # trajectory currently executing from the planner topic.
            self.server.set_aborted(result, text)
            return
        try:
            self._run_trajectory(goal.trajectory, action_mode=True)
        finally:
            self._capture_hold_state()
            self._execution_lock.release()

    def _fail(self, action_mode, code, text):
        if action_mode:
            self._abort(code, text)
        else:
            self._stop()
            rospy.logerr("planned trajectory failed: %s", text)

    def _run_trajectory(self, trajectory, action_mode):
        try:
            time_values, q_ref, dq_ref, ddq_ref = self._trajectory_arrays(
                trajectory)
        except Exception as exc:
            self._fail(action_mode, FollowJointTrajectoryResult.INVALID_GOAL,
                       str(exc))
            return
        state = self._state()
        if state is None:
            self._fail(action_mode, FollowJointTrajectoryResult.INVALID_GOAL,
                       "no complete 12-joint q/dq feedback")
            return
        delayed_q, delayed_dq, _ = state
        start_error = float(np.max(np.abs(delayed_q - q_ref[0])))
        if start_error > self.start_tolerance:
            text = "trajectory start error {:.6f} rad".format(start_error)
            rospy.logwarn(text)
            if self.reject_start_mismatch:
                self._fail(action_mode,
                           FollowJointTrajectoryResult.INVALID_GOAL, text)
                return

        start_time = rospy.Time.now()
        finish_time = float(time_values[-1]) + self.final_hold_time
        rate = rospy.Rate(1.0 / self.control_period)
        feedback = FollowJointTrajectoryFeedback(joint_names=list(self.joint_names))
        while not rospy.is_shutdown():
            if action_mode and self.server.is_preempt_requested():
                self._stop()
                self.server.set_preempted(text="preempted")
                return
            now = rospy.Time.now()
            elapsed = (now - start_time).to_sec()
            current = self._state()
            if current is None or (now - current[2]).to_sec() > self.state_timeout:
                self._fail(
                    action_mode,
                    FollowJointTrajectoryResult.PATH_TOLERANCE_VIOLATED,
                    "joint-state feedback timeout")
                return
            current_q, current_dq, _ = current
            desired_q, desired_dq, desired_ddq = interpolate_reference(
                time_values, q_ref, dq_ref, ddq_ref, elapsed)
            torque = self._dynamics_torque(
                delayed_q, delayed_dq,
                desired_q, desired_dq, desired_ddq)
            self._publish_torque(torque)

            feedback.header.stamp = now
            feedback.desired.positions = desired_q.tolist()
            feedback.desired.velocities = desired_dq.tolist()
            feedback.desired.accelerations = desired_ddq.tolist()
            feedback.desired.time_from_start = rospy.Duration.from_sec(elapsed)
            feedback.actual.positions = current_q.tolist()
            feedback.actual.velocities = current_dq.tolist()
            feedback.actual.time_from_start = rospy.Duration.from_sec(elapsed)
            feedback.error.positions = (desired_q - current_q).tolist()
            feedback.error.velocities = (desired_dq - current_dq).tolist()
            feedback.error.time_from_start = rospy.Duration.from_sec(elapsed)
            if action_mode:
                self.server.publish_feedback(feedback)
            # Simulink Unit Delay is updated after the control output.
            delayed_q, delayed_dq = current_q, current_dq
            if elapsed >= finish_time:
                break
            rate.sleep()

        final_state = self._state()
        position_error = float(np.max(np.abs(final_state[0] - q_ref[-1])))
        velocity_error = float(np.max(np.abs(final_state[1] - dq_ref[-1])))
        if (position_error > self.goal_position_tolerance
                or velocity_error > self.goal_velocity_tolerance):
            self._fail(
                action_mode,
                FollowJointTrajectoryResult.GOAL_TOLERANCE_VIOLATED,
                "final q/dq error {:.6f}/{:.6f}".format(
                    position_error, velocity_error))
            return
        if action_mode:
            result = FollowJointTrajectoryResult(
                error_code=FollowJointTrajectoryResult.SUCCESSFUL,
                error_string="success")
            self.server.set_succeeded(result, "success")
        else:
            rospy.loginfo("planned trajectory completed successfully")


def main():
    rospy.init_node("dual_elfin03_computed_torque_controller", anonymous=False)
    DualElfin03ComputedTorqueController()
    rospy.spin()


if __name__ == "__main__":
    main()
