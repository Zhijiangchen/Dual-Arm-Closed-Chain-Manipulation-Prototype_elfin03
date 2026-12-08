#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MuJoCo plant/viewer replacing the former Simulink MuJoCo plant block."""
from __future__ import absolute_import, division, print_function

import threading
import time
import subprocess
import sys

import mujoco
import mujoco.viewer
import numpy as np
import rospy

from geometry_msgs.msg import WrenchStamped
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


JOINT_NAMES = [
    "l_elfin_joint1", "l_elfin_joint2", "l_elfin_joint3",
    "l_elfin_joint4", "l_elfin_joint5", "l_elfin_joint6",
    "r_elfin_joint1", "r_elfin_joint2", "r_elfin_joint3",
    "r_elfin_joint4", "r_elfin_joint5", "r_elfin_joint6",
]
ACTUATOR_NAMES = [name + "_tau" for name in JOINT_NAMES]


def _viewer_context_available():
    """Probe GLFW in a child process so glfw.terminate cannot poison MuJoCo.

    Some NVIDIA/GLX combinations crash when GLFW is initialized, terminated,
    and then initialized again by mujoco.viewer in the same process.  A child
    probe also contains a native GLFW/GLX segfault instead of killing the ROS
    plant process.
    """
    probe = (
        "import glfw,sys; "
        "ok=glfw.init(); "
        "glfw.window_hint(glfw.VISIBLE,glfw.FALSE) if ok else None; "
        "w=glfw.create_window(16,16,'mujoco_gl_probe',None,None) if ok else None; "
        "glfw.destroy_window(w) if w is not None else None; "
        "glfw.terminate() if ok else None; "
        "sys.exit(0 if w is not None else 1)"
    )
    try:
        return subprocess.call(
            [sys.executable, "-c", probe],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) == 0
    except Exception as exc:
        rospy.logwarn("MuJoCo viewer GL probe failed: %s", exc)
        return False


def _name_id(model, object_type, name):
    identifier = mujoco.mj_name2id(model, object_type, name)
    if identifier < 0:
        raise ValueError("MuJoCo model is missing {}".format(name))
    return int(identifier)


class DualElfin03MujocoBridge(object):
    def __init__(self):
        self.model_xml = str(rospy.get_param("~model_xml"))
        self.model = mujoco.MjModel.from_xml_path(self.model_xml)
        self.data = mujoco.MjData(self.model)
        self.show_viewer = bool(rospy.get_param("~show_viewer", True))
        self.realtime_factor = float(rospy.get_param("~realtime_factor", 1.0))
        self.feedback_period = float(rospy.get_param("~feedback_period", 0.004))
        self.command_timeout = float(rospy.get_param("~command_timeout", 0.1))
        self.wait_for_first_command = bool(rospy.get_param(
            "~wait_for_first_command", True))
        self.publish_clock = bool(rospy.get_param("~publish_clock", False))
        if self.realtime_factor <= 0.0 or self.feedback_period <= 0.0:
            raise ValueError("realtime_factor and feedback_period must be positive")

        self.joint_ids = np.asarray([
            _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in JOINT_NAMES], dtype=int)
        self.actuator_ids = np.asarray([
            _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in ACTUATOR_NAMES], dtype=int)
        self.qpos_addresses = self.model.jnt_qposadr[self.joint_ids].astype(int)
        self.dof_addresses = self.model.jnt_dofadr[self.joint_ids].astype(int)
        self.sensor_ids = {
            name: _name_id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            for name in ("l_force", "l_torque", "r_force", "r_torque")}

        initial_q = np.asarray(rospy.get_param("~initial_q", [0.0] * 12),
                               dtype=float).reshape(-1)
        if initial_q.size != 12 or not np.all(np.isfinite(initial_q)):
            raise ValueError("initial_q must contain 12 finite values")
        self.data.qpos[self.qpos_addresses] = initial_q
        mujoco.mj_forward(self.model, self.data)

        self._command_lock = threading.Lock()
        self._command = np.zeros(12)
        self._last_command_wall = None
        self._command_received = False
        self.joint_state_publisher = rospy.Publisher(
            str(rospy.get_param("~joint_state_topic", "/joint_states")),
            JointState, queue_size=1)
        self.left_wrench_publisher = rospy.Publisher(
            str(rospy.get_param("~left_wrench_topic", "/mujoco/left_wrench")),
            WrenchStamped, queue_size=1)
        self.right_wrench_publisher = rospy.Publisher(
            str(rospy.get_param("~right_wrench_topic", "/mujoco/right_wrench")),
            WrenchStamped, queue_size=1)
        self.clock_publisher = rospy.Publisher("/clock", Clock, queue_size=1)
        self.command_subscriber = rospy.Subscriber(
            str(rospy.get_param(
                "~torque_command_topic", "/dual_elfin03/mujoco/torque_command")),
            Float64MultiArray, self._command_callback,
            queue_size=1, tcp_nodelay=True)

        expected_step = 0.001
        if abs(float(self.model.opt.timestep) - expected_step) > 1.0e-12:
            raise ValueError("XML timestep must remain 0.001 s")
        feedback_ratio = self.feedback_period/float(self.model.opt.timestep)
        if (feedback_ratio < 1.0
                or abs(feedback_ratio-round(feedback_ratio)) > 1.0e-12):
            raise ValueError(
                "feedback_period must be an integer multiple of the MuJoCo timestep")
        rospy.loginfo("MuJoCo dual Elfin03 loaded: nq=%d nv=%d nu=%d, dt=%.4f",
                      self.model.nq, self.model.nv, self.model.nu,
                      self.model.opt.timestep)

    def _command_callback(self, message):
        command = np.asarray(message.data, dtype=float).reshape(-1)
        if command.size != 12 or not np.all(np.isfinite(command)):
            rospy.logerr_throttle(1.0, "ignored torque command: expected 12 finite values")
            return
        with self._command_lock:
            self._command = command.copy()
            self._last_command_wall = time.monotonic()
            self._command_received = True

    def _has_received_command(self):
        with self._command_lock:
            return self._command_received

    def _active_command(self):
        with self._command_lock:
            if (self._last_command_wall is None
                    or time.monotonic() - self._last_command_wall
                    > self.command_timeout):
                return np.zeros(12)
            return self._command.copy()

    def _sensor(self, name):
        sensor_id = self.sensor_ids[name]
        address = int(self.model.sensor_adr[sensor_id])
        dimension = int(self.model.sensor_dim[sensor_id])
        return np.asarray(self.data.sensordata[address:address + dimension]).copy()

    @staticmethod
    def _wrench_message(stamp, frame_id, force, torque):
        message = WrenchStamped()
        message.header.stamp = stamp
        message.header.frame_id = frame_id
        message.wrench.force.x, message.wrench.force.y, message.wrench.force.z = force
        message.wrench.torque.x, message.wrench.torque.y, message.wrench.torque.z = torque
        return message

    def _publish_feedback(self):
        if self.publish_clock:
            stamp = rospy.Time.from_sec(float(self.data.time))
            self.clock_publisher.publish(Clock(clock=stamp))
        else:
            stamp = rospy.Time.now()
        message = JointState()
        message.header.stamp = stamp
        message.name = list(JOINT_NAMES)
        message.position = self.data.qpos[self.qpos_addresses].tolist()
        message.velocity = self.data.qvel[self.dof_addresses].tolist()
        message.effort = self.data.ctrl[self.actuator_ids].tolist()
        self.joint_state_publisher.publish(message)
        self.left_wrench_publisher.publish(self._wrench_message(
            stamp, "l_ft_site", self._sensor("l_force"),
            self._sensor("l_torque")))
        self.right_wrench_publisher.publish(self._wrench_message(
            stamp, "r_ft_site", self._sensor("r_force"),
            self._sensor("r_torque")))

    def _simulation_loop(self, viewer=None):
        timestep = float(self.model.opt.timestep)
        feedback_steps = max(1, int(round(self.feedback_period / timestep)))
        next_wall = time.perf_counter()
        next_viewer_sync = next_wall
        step_count = 0
        next_frozen_feedback = next_wall
        while not rospy.is_shutdown() and (viewer is None or viewer.is_running()):
            # ROS/Pinocchio startup takes longer than MuJoCo model loading. Keep
            # publishing the exact initial state, but do not let gravity advance
            # the plant until the controller has produced its first command.
            if self.wait_for_first_command and not self._has_received_command():
                now = time.perf_counter()
                if now >= next_frozen_feedback:
                    self._publish_feedback()
                    next_frozen_feedback = now + self.feedback_period
                if viewer is not None and now >= next_viewer_sync:
                    viewer.sync()
                    next_viewer_sync = now + 1.0 / 60.0
                time.sleep(min(timestep / self.realtime_factor, 0.01))
                next_wall = time.perf_counter()
                continue
            self.data.ctrl[self.actuator_ids] = self._active_command()
            mujoco.mj_step(self.model, self.data)
            step_count += 1
            if step_count % feedback_steps == 0:
                self._publish_feedback()
            now = time.perf_counter()
            if viewer is not None and now >= next_viewer_sync:
                viewer.sync()
                next_viewer_sync = now + 1.0 / 60.0
            next_wall += timestep / self.realtime_factor
            delay = next_wall - time.perf_counter()
            if delay > 0.0:
                time.sleep(delay)
            elif delay < -0.1:
                next_wall = time.perf_counter()

    def run(self):
        if self.show_viewer and _viewer_context_available():
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                self._simulation_loop(viewer)
        else:
            if self.show_viewer:
                rospy.logerr(
                    "MuJoCo viewer unavailable; continuing headless. "
                    "Check DISPLAY/Xauthority/OpenGL in the container.")
            self._simulation_loop()


def main():
    rospy.init_node("dual_elfin03_mujoco_bridge", anonymous=False)
    DualElfin03MujocoBridge().run()


if __name__ == "__main__":
    main()
