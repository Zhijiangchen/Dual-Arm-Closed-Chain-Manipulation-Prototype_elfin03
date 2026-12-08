#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ROS wrapper for the MATLAB HPS-FT060E TimeSync Calibrated V5 processor."""
from __future__ import absolute_import, division, print_function

import threading
import numpy as np
import rospy
from geometry_msgs.msg import WrenchStamped
from std_msgs.msg import Bool, Float64MultiArray, Int8

from dual_elfin03_adaptive_compliance import (
    HPSFT060EProcessor, LatestSampleMailbox)


def _vector(message):
    wrench = message.wrench
    return np.asarray([wrench.force.x, wrench.force.y, wrench.force.z,
                       wrench.torque.x, wrench.torque.y, wrench.torque.z])


def _message(values, source):
    message = WrenchStamped()
    message.header = source.header
    message.wrench.force.x, message.wrench.force.y, message.wrench.force.z = values[:3]
    message.wrench.torque.x, message.wrench.torque.y, message.wrench.torque.z = values[3:]
    return message


class HPSFT060ENode(object):
    def __init__(self):
        self.side = str(rospy.get_param("~side"))
        config = rospy.get_param("/force_sensor/hps_ft060e")
        calibration = np.asarray(config["calibration_matrix"], dtype=float)
        offset = np.asarray(config["calibration_offset"], dtype=float)
        self.processor = HPSFT060EProcessor(
            config["force_sign_{}".format(self.side)], config["low_pass_cutoff_hz"],
            config["normal_axis_sensor"], config["gravity_wrench_{}".format(self.side)],
            calibration, offset, config["tare_duration"],
            config["minimum_tare_samples"], config["stale_timeout"],
            config.get("tare_stability_rate_limits"),
            config.get("tare_stability_hold_time", 0.0))
        self.lock = threading.Lock()
        self.mailbox = LatestSampleMailbox(6)
        self.mode = -1
        self.reset_pending = True
        self.last_raw = np.zeros(6)
        self.last_message = WrenchStamped()
        self.last_receive = None
        self.last_result = None
        self.output = rospy.Publisher(rospy.get_param("~output_topic"),
                                      WrenchStamped, queue_size=1)
        self.ready = rospy.Publisher(rospy.get_param("~ready_topic"), Bool,
                                     queue_size=1, latch=True)
        self.valid = rospy.Publisher(rospy.get_param("~valid_topic"), Bool,
                                     queue_size=1, latch=True)
        self.diagnostics = rospy.Publisher(
            rospy.get_param("~diagnostics_topic"), Float64MultiArray, queue_size=1)
        rospy.Subscriber(rospy.get_param("~mode_topic"), Int8,
                         self._mode_callback, queue_size=1)
        rospy.Subscriber(rospy.get_param("~input_topic"), WrenchStamped,
                         self._wrench_callback, queue_size=1,
                         buff_size=int(config.get("subscriber_buffer_bytes", 4096)),
                         tcp_nodelay=True)
        self.ready.publish(Bool(data=False)); self.valid.publish(Bool(data=False))
        rospy.Timer(rospy.Duration.from_sec(1.0/float(config["update_rate"])),
                    self._timer)

    def _mode_callback(self, message):
        with self.lock:
            new_mode = int(message.data)
            if new_mode < 0 and self.mode >= 0:
                self.processor.reset()
                self.mailbox.reset()
                self.reset_pending = True
            elif self.mode < 0:
                self.reset_pending = True
            self.mode = new_mode

    def _process(self, valid_sample, now):
        if self.mode < 0:
            # The grasp start service still requires fresh dual wrench messages.
            # Publish a zero wrench while inactive, exactly matching the disabled
            # Simulink subsystem output, without exposing un-tared measurements.
            self.output.publish(_message(np.zeros(6), self.last_message))
            self.ready.publish(Bool(data=False)); self.valid.publish(Bool(data=False))
            return
        result = self.processor.step(
            self.last_raw, self.mode, self.reset_pending, valid_sample, now)
        self.reset_pending = False
        self.last_result = result
        if (int(self.mode) == 0 and not result[5]
                and result[8] >= self.processor.tare_duration):
            rospy.logwarn_throttle(
                2.0,
                "%s HPS TARE minimum time reached; waiting for stable bias "
                "rate (stable %.2f/%.2f s, rate=%s)",
                self.side, self.processor.tare_stable_elapsed,
                self.processor.tare_stability_hold_time,
                np.array2string(self.processor.x_hat[1], precision=5))
        self.output.publish(_message(result[0], self.last_message))
        self.ready.publish(Bool(data=result[5]))
        self.valid.publish(Bool(data=result[6]))
        diagnostic = np.concatenate((
            result[2], result[3], result[4],
            [result[1], result[7], float(result[5]), float(result[6]), result[8]]))
        self.diagnostics.publish(Float64MultiArray(data=diagnostic.tolist()))

    def _wrench_callback(self, message):
        with self.lock:
            receive_time = rospy.Time.now().to_sec()
            source_time = message.header.stamp.to_sec()
            if self.mailbox.update(
                    _vector(message), source_time, receive_time):
                self.last_message = message
            else:
                rospy.logwarn_throttle(
                    1.0, "%s HPS-FT060E rejected out-of-order frame", self.side)

    def _timer(self, _event):
        if rospy.is_shutdown():
            return
        with self.lock:
            raw, receive_time, is_new = self.mailbox.consume()
            if raw is None:
                return
            self.last_raw = raw
            self.last_receive = rospy.Time.from_sec(receive_time)
            now = rospy.Time.now()
            # Exactly one newest sample is consumed per 250 Hz control tick.
            # Faster intermediate sensor frames are overwritten in the
            # capacity-one mailbox instead of building a FIFO backlog.
            try:
                self._process(is_new, now.to_sec())
            except rospy.ROSException:
                if not rospy.is_shutdown():
                    raise


if __name__ == "__main__":
    rospy.init_node("hps_ft060e_processor", anonymous=False)
    HPSFT060ENode()
    rospy.spin()
