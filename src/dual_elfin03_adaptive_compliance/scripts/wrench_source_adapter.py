#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Normalize MuJoCo or HPS-FT060 WrenchStamped topics without changing data."""
from __future__ import absolute_import, division, print_function
import rospy
from geometry_msgs.msg import WrenchStamped


class WrenchSourceAdapter(object):
    def __init__(self):
        side = str(rospy.get_param("~side"))
        output_default = rospy.get_param(
            "/force_sensor/{}_canonical_topic".format(side))
        self.publisher = rospy.Publisher(
            rospy.get_param("~output_topic", output_default),
            WrenchStamped, queue_size=1)
        rospy.Subscriber(rospy.get_param("~input_topic"), WrenchStamped,
                         self._callback, queue_size=1, tcp_nodelay=True)

    def _callback(self, message):
        # HPS-FT060 calibration/Kalman/drift stages attach at this boundary.
        # MuJoCo remains a transparent pass-through from XML sensordata.
        self.publisher.publish(message)


if __name__ == "__main__":
    rospy.init_node("wrench_source_adapter", anonymous=False)
    WrenchSourceAdapter()
    rospy.spin()
