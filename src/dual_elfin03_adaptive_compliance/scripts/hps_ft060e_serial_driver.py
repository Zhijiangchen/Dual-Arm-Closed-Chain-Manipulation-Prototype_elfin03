#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Read one HPS-FT060E serial stream and publish its newest valid FT frame."""
from __future__ import absolute_import, division, print_function

import threading
import time

import rospy
import serial
from geometry_msgs.msg import WrenchStamped
from std_srvs.srv import Trigger, TriggerResponse

from dual_elfin03_adaptive_compliance.hps_ft060e_protocol import (
    FrameParser, HARDWARE_ZERO_COMMAND, START_COMMAND, STOP_COMMAND,
    parse_ft_frame)


class HPSFT060ESerialDriver(object):
    def __init__(self):
        self.side = str(rospy.get_param("~side")).strip().lower()
        if self.side not in ("left", "right"):
            raise ValueError("~side must be left or right")
        self.port = str(rospy.get_param("~port"))
        self.baudrate = int(rospy.get_param("~baudrate", 1500000))
        self.topic = str(rospy.get_param(
            "~output_topic", "/hps_ft060/{}/wrench".format(self.side)))
        self.frame_id = str(rospy.get_param(
            "~frame_id", "{}_ft_sensor".format(self.side)))
        self.read_timeout = float(rospy.get_param("~read_timeout", 0.02))
        self.start_stream_on_open = bool(rospy.get_param(
            "~start_stream_on_open", True))
        self.stream_watchdog_timeout = float(rospy.get_param(
            "~stream_watchdog_timeout", 1.0))
        self.reconnect_interval = float(rospy.get_param(
            "~reconnect_interval", 1.0))
        if self.baudrate <= 0 or self.read_timeout <= 0.0:
            raise ValueError("baudrate and read_timeout must be positive")
        if self.stream_watchdog_timeout <= 0.0:
            raise ValueError("stream_watchdog_timeout must be positive")
        if self.reconnect_interval <= 0.0:
            raise ValueError("reconnect_interval must be positive")

        # Shutdown hooks can run while a serial read holds this lock.
        self.lock = threading.RLock()
        self.parser = FrameParser()
        self.valid_frames = 0
        self.crc_errors = 0
        self.abnormal_frames = 0
        self.skipped_older_frames = 0
        self.streaming = False
        self.last_valid_wall = time.time()
        self.last_recovery_wall = 0.0
        self.serial = None
        self.publisher = rospy.Publisher(
            self.topic, WrenchStamped, queue_size=1)
        self.zero_service = rospy.Service(
            "/hps_ft060/{}/hardware_zero".format(self.side),
            Trigger, self._hardware_zero)
        rospy.on_shutdown(self.shutdown)

        try:
            with self.lock:
                self._open_serial_locked()
        except (serial.SerialException, IOError, OSError) as error:
            with self.lock:
                self._close_serial_locked()
            rospy.logwarn(
                "%s HPS is not available yet at %s: %s; waiting for device",
                self.side, self.port, error)

    def _serial_is_open_locked(self):
        if self.serial is None:
            return False
        return bool(self.serial.is_open if hasattr(self.serial, "is_open")
                    else self.serial.isOpen())

    def _open_serial_locked(self):
        """Resolve the udev alias afresh and open a new CH340 descriptor."""
        self._close_serial_locked()
        self.serial = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_EVEN,
            stopbits=serial.STOPBITS_ONE,
            timeout=self.read_timeout,
            write_timeout=1.0,
            xonxoff=False,
            rtscts=False,
            dsrdtr=False,
        )
        self.streaming = False
        self._reset_input_locked()
        if self.start_stream_on_open:
            self._start_stream_locked()
        self.last_valid_wall = time.time()
        rospy.loginfo(
            "%s HPS-FT060E serial ready: port=%s baud=%d format=8E1 topic=%s",
            self.side, self.port, self.baudrate, self.topic)

    def _close_serial_locked(self):
        """Drop the old descriptor; do not trust it enough to send STOP."""
        old_serial = self.serial
        self.serial = None
        self.streaming = False
        self.parser.reset()
        if old_serial is None:
            return
        try:
            is_open = (old_serial.is_open
                       if hasattr(old_serial, "is_open")
                       else old_serial.isOpen())
            if is_open:
                old_serial.close()
        except Exception:
            pass

    def _reset_input_locked(self):
        if hasattr(self.serial, "reset_input_buffer"):
            self.serial.reset_input_buffer()
        else:
            self.serial.flushInput()
        self.parser.reset()

    def _write_locked(self, command):
        written = self.serial.write(command)
        self.serial.flush()
        if written != len(command):
            raise IOError(
                "short serial write: {} of {} bytes".format(
                    written, len(command)))

    def _start_stream_locked(self):
        self._write_locked(START_COMMAND)
        time.sleep(0.25)
        self._reset_input_locked()
        self.streaming = True

    def _stop_stream_locked(self):
        self._write_locked(STOP_COMMAND)
        self.streaming = False

    def _available_locked(self):
        if hasattr(self.serial, "in_waiting"):
            return int(self.serial.in_waiting)
        return int(self.serial.inWaiting())

    def _hardware_zero(self, _request):
        try:
            with self.lock:
                if not self._serial_is_open_locked():
                    raise IOError("serial device is disconnected")
                was_streaming = self.streaming
                if was_streaming:
                    self._stop_stream_locked()
                    time.sleep(0.05)
                self._reset_input_locked()
                self._write_locked(HARDWARE_ZERO_COMMAND)
                time.sleep(0.25)
                self._reset_input_locked()
                if was_streaming or self.start_stream_on_open:
                    self._start_stream_locked()
            rospy.logwarn(
                "%s HPS-FT060E hardware zero completed", self.side)
            return TriggerResponse(
                success=True,
                message="{} hardware zero completed".format(self.side))
        except Exception as error:
            rospy.logerr(
                "%s HPS-FT060E hardware zero failed: %s", self.side, error)
            return TriggerResponse(success=False, message=str(error))

    def _publish(self, values):
        message = WrenchStamped()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = self.frame_id
        message.wrench.force.x = values[0]
        message.wrench.force.y = values[1]
        message.wrench.force.z = values[2]
        message.wrench.torque.x = values[3]
        message.wrench.torque.y = values[4]
        message.wrench.torque.z = values[5]
        self.publisher.publish(message)

    def _recover_stalled_stream(self):
        now = time.time()
        if (now-self.last_valid_wall < self.stream_watchdog_timeout
                or now-self.last_recovery_wall < self.stream_watchdog_timeout):
            return
        self.last_recovery_wall = now
        rospy.logwarn(
            "%s HPS has produced no valid frame for %.2f s; reopening serial",
            self.side, now-self.last_valid_wall)
        with self.lock:
            self._close_serial_locked()
            time.sleep(0.05)
            self._open_serial_locked()

    def step(self):
        with self.lock:
            if not self._serial_is_open_locked():
                raise IOError("serial device is disconnected")
            count = self._available_locked()
            data = self.serial.read(max(1, count))
            if data:
                frames, crc_errors = self.parser.feed(data)
            else:
                frames, crc_errors = [], 0
        if not data:
            self._recover_stalled_stream()
            return
        self.crc_errors += int(crc_errors)
        valid = []
        for frame in frames:
            if int(frame[4]) == 0:
                valid.append(frame)
            else:
                self.abnormal_frames += 1
        if not valid:
            self._recover_stalled_stream()
            return
        self.last_valid_wall = time.time()
        self.valid_frames += len(valid)
        self.skipped_older_frames += max(0, len(valid) - 1)
        self._publish(parse_ft_frame(valid[-1]))
        rospy.loginfo_throttle(
            10.0,
            "%s HPS frames valid=%d crc_errors=%d abnormal=%d skipped_old=%d",
            self.side, self.valid_frames, self.crc_errors,
            self.abnormal_frames, self.skipped_older_frames)

    def run(self):
        while not rospy.is_shutdown():
            try:
                with self.lock:
                    connected = self._serial_is_open_locked()
                if not connected:
                    now = time.time()
                    if now-self.last_recovery_wall >= self.reconnect_interval:
                        self.last_recovery_wall = now
                        with self.lock:
                            self._open_serial_locked()
                    else:
                        rospy.sleep(0.05)
                        continue
                self.step()
            except (serial.SerialException, IOError, OSError, ValueError) as error:
                rospy.logerr_throttle(
                    1.0, "%s HPS serial unavailable: %s; reconnecting",
                    self.side, error)
                with self.lock:
                    self._close_serial_locked()
                rospy.sleep(0.05)

    def shutdown(self):
        try:
            with self.lock:
                if self._serial_is_open_locked():
                    if self.streaming:
                        try:
                            self._stop_stream_locked()
                        except Exception:
                            pass
                self._close_serial_locked()
        except Exception as error:
            rospy.logwarn(
                "%s HPS serial shutdown failed: %s", self.side, error)


def main():
    rospy.init_node("hps_ft060e_serial_driver", anonymous=False)
    HPSFT060ESerialDriver().run()


if __name__ == "__main__":
    main()
