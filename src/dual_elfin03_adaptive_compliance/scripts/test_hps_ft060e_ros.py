#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Deterministic ROS smoke test for the converted HPS-FT060E processor."""
from __future__ import absolute_import, division, print_function

import sys
import numpy as np
import rospy
from geometry_msgs.msg import WrenchStamped
from std_msgs.msg import Bool, Int8


def _message(values):
    result = WrenchStamped()
    result.header.stamp = rospy.Time.now()
    result.header.frame_id = "hps_ft060e_test"
    result.wrench.force.x, result.wrench.force.y, result.wrench.force.z = values[:3]
    result.wrench.torque.x, result.wrench.torque.y, result.wrench.torque.z = values[3:]
    return result


class ProcessorSmokeTest(object):
    def __init__(self):
        self.ready = False
        self.valid = False
        self.output = None
        self.raw_pub = rospy.Publisher("/hps_ft060e/test/raw", WrenchStamped,
                                       queue_size=1)
        self.mode_pub = rospy.Publisher("/hps_ft060e/test/mode", Int8,
                                        queue_size=1, latch=True)
        rospy.Subscriber("/hps_ft060e/test/ready", Bool,
                         lambda message: setattr(self, "ready", bool(message.data)))
        rospy.Subscriber("/hps_ft060e/test/valid", Bool,
                         lambda message: setattr(self, "valid", bool(message.data)))
        rospy.Subscriber("/hps_ft060e/test/output", WrenchStamped,
                         self._output)

    def _output(self, message):
        wrench = message.wrench
        self.output = np.asarray([
            wrench.force.x, wrench.force.y, wrench.force.z,
            wrench.torque.x, wrench.torque.y, wrench.torque.z])

    def run(self):
        rate = rospy.Rate(250)
        # Hardware Zero precedes software TARE in the V5 procedure, so the
        # synthetic residual must remain inside the MATLAB innovation gates.
        baseline = np.asarray([0.2, -0.1, 0.3, 0.01, -0.02, 0.03])
        applied = np.asarray([2.0, -1.0, 4.0, 0.03, -0.02, 0.01])
        self.mode_pub.publish(Int8(data=0))
        start = rospy.Time.now().to_sec()
        while not rospy.is_shutdown() and rospy.Time.now().to_sec()-start < 1.25:
            self.raw_pub.publish(_message(baseline)); rate.sleep()
        if not self.ready:
            raise AssertionError("TARE did not become ready")
        self.mode_pub.publish(Int8(data=1))
        start = rospy.Time.now().to_sec()
        while not rospy.is_shutdown() and rospy.Time.now().to_sec()-start < 0.50:
            self.raw_pub.publish(_message(baseline+applied)); rate.sleep()
        expected = applied.copy(); expected[2] *= 0.971441940531611
        if not self.valid:
            raise AssertionError("measurement mode did not become valid")
        if self.output is None or np.max(np.abs(self.output-expected)) > 0.20:
            raise AssertionError("processed wrench mismatch: {} != {}".format(
                self.output, expected))
        rospy.loginfo("HPS-FT060E ROS smoke test PASS: %s", self.output)


if __name__ == "__main__":
    rospy.init_node("test_hps_ft060e_ros", anonymous=False)
    try:
        ProcessorSmokeTest().run()
    except Exception as exception:
        rospy.logerr("HPS-FT060E ROS smoke test FAIL: %s", exception)
        sys.exit(1)
