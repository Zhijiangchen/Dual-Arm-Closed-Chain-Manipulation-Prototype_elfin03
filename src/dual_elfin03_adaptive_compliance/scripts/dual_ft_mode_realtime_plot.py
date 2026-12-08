#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Live dual 6-D FT, grasp mode and Fg plot with CSV/MAT/PNG recording."""
from __future__ import absolute_import, division, print_function

import os
import threading
import time
import numpy as np
import rospy
from geometry_msgs.msg import WrenchStamped
from std_msgs.msg import Bool, Float64MultiArray, UInt8


def _wrench(message):
    value = message.wrench
    return np.asarray([value.force.x, value.force.y, value.force.z,
                       value.torque.x, value.torque.y, value.torque.z])


class DualFTModePlotter(object):
    def __init__(self):
        self.lock = threading.Lock()
        self.left = np.zeros(6); self.right = np.zeros(6)
        self.mode = 0.0; self.transport_mode = 0.0
        self.fg = 0.0; self.fd = 0.0
        self.delta = 0.0; self.delta_dot = 0.0
        self.adaptive_mass = 0.0; self.adaptive_damping = 0.0
        self.environment_damping = 0.0; self.environment_stiffness = 0.0
        self.absolute_error = 0.0; self.relative_error = 0.0
        self.stable_time = 0.0; self.force_tolerance = 0.0
        self.force_error = 0.0
        self.force_gate_ok = 0.0; self.balance_gate_ok = 0.0
        self.velocity_gate_ok = 0.0; self.pose_gate_ok = 0.0
        self.active = False; self.start_time = None
        self.rows = []
        self.output_directory = os.path.abspath(os.path.expanduser(
            str(rospy.get_param("~output_directory", "/root/dual_elfin03_outputs"))))
        self.window = float(rospy.get_param("~window_seconds", 60.0))
        self.show = bool(rospy.get_param("~show_plot", True))
        self.rate_hz = float(rospy.get_param("~sample_rate", 50.0))
        self.plot_rate_hz = float(rospy.get_param("~plot_rate", 5.0))
        rospy.Subscriber(rospy.get_param("~left_topic"), WrenchStamped,
                         self._left, queue_size=1)
        rospy.Subscriber(rospy.get_param("~right_topic"), WrenchStamped,
                         self._right, queue_size=1)
        rospy.Subscriber(rospy.get_param("~state_topic"), UInt8,
                         self._state, queue_size=1)
        rospy.Subscriber(rospy.get_param("~transport_state_topic"), UInt8,
                         self._transport_state, queue_size=1)
        rospy.Subscriber(rospy.get_param("~diagnostics_topic"), Float64MultiArray,
                         self._diagnostics, queue_size=1)
        rospy.Subscriber(rospy.get_param("~pregrasp_active_topic"), Bool,
                         self._active, queue_size=1)
        self.figure = self.axes = self.lines = None
        if self.show:
            self._create_figure()
        # Sampling must not share the Matplotlib GUI loop.  canvas.draw can
        # take 100--180 ms under Docker/X11 and previously reduced the CSV to
        # about 7 Hz even though sample_rate was configured as 50 Hz.
        self.sample_timer = rospy.Timer(
            rospy.Duration.from_sec(1.0/self.rate_hz), self._sample_timer)
        rospy.on_shutdown(self.save)

    def _sample_timer(self, _event):
        if not rospy.is_shutdown():
            self.sample()

    def _create_figure(self):
        import matplotlib.pyplot as plt
        self.plt = plt
        plt.ion()
        self.figure, self.axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
        titles = ["Left force [N]", "Right force [N]",
                  "Left torque [Nm]", "Right torque [Nm]",
                  "Grasp/transport mode", "Mean grasp force Fg [N]"]
        for axis, title in zip(self.axes.flat, titles):
            axis.set_title(title); axis.grid(True)
        self.lines = []
        for index in range(4):
            labels = ("Fx", "Fy", "Fz") if index < 2 else ("Mx", "My", "Mz")
            self.lines.append([self.axes.flat[index].plot([], [], label=label)[0]
                               for label in labels])
            self.axes.flat[index].legend(loc="upper right")
        self.lines.append([
            # Matplotlib 2.1 shipped by ROS Melodic cannot construct an empty
            # step line (it allocates 2*N-1 columns, hence N=0 is negative).
            self.axes.flat[4].step(
                [0.0], [np.nan], where="post", label="grasp mode")[0],
            self.axes.flat[4].step(
                [0.0], [np.nan], where="post", label="transport mode")[0]])
        self.lines.append([self.axes.flat[5].plot([], [], label="Fg")[0],
                           self.axes.flat[5].plot([], [], "--", label="Fd")[0]])
        self.axes.flat[4].legend(); self.axes.flat[5].legend()
        self.axes.flat[4].set_xlabel("Time from PreGrasp [s]")
        self.axes.flat[5].set_xlabel("Time from PreGrasp [s]")
        self.figure.tight_layout(); plt.show(block=False)

    def _left(self, message):
        with self.lock: self.left = _wrench(message)

    def _right(self, message):
        with self.lock: self.right = _wrench(message)

    def _state(self, message):
        with self.lock: self.mode = float(message.data)

    def _transport_state(self, message):
        with self.lock: self.transport_mode = float(message.data)

    def _diagnostics(self, message):
        if len(message.data) >= 3:
            with self.lock:
                self.fg = 0.5*(float(message.data[0])+float(message.data[1]))
                self.fd = float(message.data[2])
                if len(message.data) >= 11:
                    self.delta = float(message.data[3])
                    self.delta_dot = float(message.data[4])
                    self.adaptive_mass = float(message.data[5])
                    self.adaptive_damping = float(message.data[6])
                    self.environment_damping = float(message.data[7])
                    self.environment_stiffness = float(message.data[8])
                    self.absolute_error = float(message.data[9])
                    self.relative_error = float(message.data[10])
                if len(message.data) >= 18:
                    self.stable_time = float(message.data[11])
                    self.force_tolerance = float(message.data[12])
                    self.force_error = float(message.data[13])
                    self.force_gate_ok = float(message.data[14])
                    self.balance_gate_ok = float(message.data[15])
                    self.velocity_gate_ok = float(message.data[16])
                    self.pose_gate_ok = float(message.data[17])

    def _active(self, message):
        with self.lock:
            if bool(message.data) and not self.active:
                self.start_time = rospy.Time.now().to_sec()
                self.rows = []
            self.active = bool(message.data)

    def sample(self):
        now = rospy.Time.now().to_sec()
        with self.lock:
            if not self.active or self.start_time is None:
                return
            row = np.r_[now-self.start_time, self.left, self.right,
                        self.mode, self.transport_mode, self.fg, self.fd,
                        self.delta, self.delta_dot,
                        self.adaptive_mass, self.adaptive_damping,
                        self.environment_damping, self.environment_stiffness,
                        self.absolute_error, self.relative_error,
                        self.stable_time, self.force_tolerance,
                        self.force_error, self.force_gate_ok,
                        self.balance_gate_ok, self.velocity_gate_ok,
                        self.pose_gate_ok]
            self.rows.append(row)

    def update_plot(self):
        if not self.show or not self.rows:
            return
        with self.lock: data = np.asarray(self.rows, dtype=float)
        recent = data[data[:, 0] >= max(0.0, data[-1, 0]-self.window)]
        time_axis = recent[:, 0]
        groups = [recent[:, 1:4], recent[:, 7:10],
                  recent[:, 4:7], recent[:, 10:13]]
        for group_index, group in enumerate(groups):
            for axis_index in range(3):
                self.lines[group_index][axis_index].set_data(time_axis, group[:, axis_index])
            self.axes.flat[group_index].relim(); self.axes.flat[group_index].autoscale_view()
        self.lines[4][0].set_data(time_axis, recent[:, 13])
        self.lines[4][1].set_data(time_axis, recent[:, 14])
        self.lines[5][0].set_data(time_axis, recent[:, 15])
        self.lines[5][1].set_data(time_axis, recent[:, 16])
        for index in (4, 5):
            self.axes.flat[index].relim(); self.axes.flat[index].autoscale_view()
        self.figure.canvas.draw_idle(); self.plt.pause(0.001)

    def save(self):
        with self.lock:
            if not self.rows: return
            data = np.asarray(self.rows, dtype=float)
        if not os.path.isdir(self.output_directory):
            os.makedirs(self.output_directory)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join(self.output_directory, "dual_ft_mode_fg_"+stamp)
        header = ("time_s,left_Fx_N,left_Fy_N,left_Fz_N,left_Mx_Nm,left_My_Nm,left_Mz_Nm,"
                  "right_Fx_N,right_Fy_N,right_Fz_N,right_Mx_Nm,right_My_Nm,right_Mz_Nm,"
                  "grasp_mode,transport_mode,Fg_N,Fd_N,delta_m,delta_dot_mps,"
                  "adaptive_mass_kg,adaptive_damping_Ns_per_m,"
                  "environment_damping_Ns_per_m,environment_stiffness_N_per_m,"
                  "absolute_pose_error,relative_pose_error,stable_time_s,"
                  "force_tolerance_N,force_error_N,force_gate_ok,"
                  "balance_gate_ok,velocity_gate_ok,pose_gate_ok")
        np.savetxt(base+".csv", data, delimiter=",", header=header, comments="")
        try:
            from scipy.io import savemat
            savemat(base+".mat", {"data": data, "columns": header.split(",")})
        except Exception as exception:
            rospy.logwarn("MAT save failed: %s", exception)
        if self.figure is not None:
            try:
                self.figure.savefig(base+".png", dpi=150)
            except Exception as exception:
                # Tk may already be gone during roslaunch shutdown. CSV/MAT
                # above remain valid and shutdown must still complete.
                rospy.logwarn("PNG save failed during GUI shutdown: %s", exception)
        rospy.loginfo("saved dual FT/mode/Fg test record: %s.[csv|mat|png]", base)

    def run(self):
        if not self.show:
            rospy.spin()
            return
        rate = rospy.Rate(self.plot_rate_hz)
        while not rospy.is_shutdown():
            self.update_plot(); rate.sleep()


if __name__ == "__main__":
    rospy.init_node("dual_ft_mode_realtime_plot", anonymous=False)
    DualFTModePlotter().run()
