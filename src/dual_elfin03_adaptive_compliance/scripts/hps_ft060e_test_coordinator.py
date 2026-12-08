#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Drive the standalone HPS test through 20 s TARE into measurement mode."""
from __future__ import absolute_import, division, print_function

import threading

import rospy
from std_msgs.msg import Bool, Int8, UInt8


class HPSFT060ETestCoordinator(object):
    def __init__(self):
        self.lock = threading.Lock()
        self.left_ready = False
        self.right_ready = False
        self.measurement_started = False
        self.started_at = rospy.Time.now().to_sec()
        self.mode_pub = rospy.Publisher(
            rospy.get_param("~mode_topic", "/dual_elfin03_grasp/ft_mode"),
            Int8, queue_size=1, latch=True)
        self.active_pub = rospy.Publisher(
            rospy.get_param("~active_topic", "/dual_elfin03_grasp/pregrasp_active"),
            Bool, queue_size=1, latch=True)
        self.state_pub = rospy.Publisher(
            rospy.get_param("~state_topic", "/dual_elfin03_grasp/state"),
            UInt8, queue_size=1, latch=True)
        rospy.Subscriber(
            rospy.get_param("~left_ready_topic", "/dual_elfin03/ft/left/tare_ready"),
            Bool, self._left_ready, queue_size=1)
        rospy.Subscriber(
            rospy.get_param("~right_ready_topic", "/dual_elfin03/ft/right/tare_ready"),
            Bool, self._right_ready, queue_size=1)

        # Mode 0 is the same stationary TARE phase used after PreGrasp.
        self.active_pub.publish(Bool(data=True))
        self.state_pub.publish(UInt8(data=0))
        self.mode_pub.publish(Int8(data=0))
        rospy.loginfo(
            "standalone dual HPS test started: keep both sensors stationary "
            "during the configured 20 s TARE")
        rospy.Timer(rospy.Duration(0.1), self._timer)

    def _left_ready(self, message):
        with self.lock:
            self.left_ready = bool(message.data)

    def _right_ready(self, message):
        with self.lock:
            self.right_ready = bool(message.data)

    def _timer(self, _event):
        with self.lock:
            if self.measurement_started or not (self.left_ready and self.right_ready):
                if (not self.measurement_started
                        and rospy.Time.now().to_sec()-self.started_at > 2.0):
                    rospy.logwarn_throttle(
                        2.0,
                        "waiting for dual HPS TARE: left_ready=%s "
                        "right_ready=%s",
                        self.left_ready, self.right_ready)
                return
            self.measurement_started = True
        # Switch only after both independent processors report completed TARE.
        self.mode_pub.publish(Int8(data=1))
        self.state_pub.publish(UInt8(data=1))
        rospy.loginfo(
            "both HPS-FT060E TARE operations complete; switched to live "
            "filtered measurement mode")


if __name__ == "__main__":
    rospy.init_node("hps_ft060e_test_coordinator", anonymous=False)
    HPSFT060ETestCoordinator()
    rospy.spin()
