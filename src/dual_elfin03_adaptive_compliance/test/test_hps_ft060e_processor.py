from __future__ import absolute_import, division, print_function

import unittest
import numpy as np

from dual_elfin03_adaptive_compliance.hps_ft060e import (
    HPSFT060EProcessor, LatestSampleMailbox)


class LatestSampleMailboxTest(unittest.TestCase):
    def test_multiple_sensor_updates_are_coalesced_to_latest_sample(self):
        mailbox = LatestSampleMailbox(6)
        mailbox.update(np.ones(6), source_time=1.0, receive_time=10.0)
        mailbox.update(np.ones(6)*2.0, source_time=1.001, receive_time=10.001)
        value, receive_time, is_new = mailbox.consume()
        np.testing.assert_allclose(value, np.ones(6)*2.0)
        self.assertEqual(receive_time, 10.001)
        self.assertTrue(is_new)
        _, _, is_new_again = mailbox.consume()
        self.assertFalse(is_new_again)

    def test_out_of_order_source_timestamp_is_rejected(self):
        mailbox = LatestSampleMailbox(6)
        self.assertTrue(mailbox.update(np.ones(6), 2.0, 20.0))
        self.assertFalse(mailbox.update(np.ones(6)*9.0, 1.0, 21.0))
        value, _, is_new = mailbox.consume()
        np.testing.assert_allclose(value, np.ones(6))
        self.assertTrue(is_new)

    def test_zero_source_timestamp_uses_latest_arrival_order(self):
        mailbox = LatestSampleMailbox(6)
        mailbox.update(np.ones(6), 0.0, 30.0)
        mailbox.update(np.ones(6)*3.0, 0.0, 30.001)
        value, _, _ = mailbox.consume()
        np.testing.assert_allclose(value, np.ones(6)*3.0)


class HPSFT060EProcessorTest(unittest.TestCase):
    def setUp(self):
        self.processor = HPSFT060EProcessor(
            force_sign=1.0, cutoff_hz=10.0, normal_axis=[0, 0, 1],
            gravity_wrench=np.zeros(6), calibration=np.diag([1, 1, 0.5, 1, 1, 1]),
            calibration_offset=np.zeros(6), tare_duration=0.2,
            minimum_tare_samples=3, stale_timeout=0.05)

    def test_tare_uses_absolute_elapsed_time_and_freezes_bias(self):
        for time_value in (0.0, 0.1, 0.2):
            result = self.processor.step([0, 0, 2, 0, 0, 0], 0, False,
                                         True, time_value)
        self.assertTrue(result[5])
        np.testing.assert_allclose(result[0], np.zeros(6))
        frozen = result[2].copy()
        result = self.processor.step([0, 0, 4, 0, 0, 0], 1, False,
                                     True, 0.21)
        self.assertTrue(result[6])
        alpha = np.exp(-2.0*np.pi*10.0*0.01)
        expected = (1.0-alpha)*0.5*(4.0-frozen[2])
        self.assertAlmostEqual(result[0][2], expected, places=8)
        np.testing.assert_allclose(result[2], frozen)

    def test_tare_requires_minimum_valid_samples(self):
        self.processor.step(np.zeros(6), 0, False, True, 0.0)
        result = self.processor.step(np.zeros(6), 0, False, True, 1.0)
        self.assertFalse(result[5])

    def test_invalid_sample_holds_filter_for_only_stale_timeout(self):
        for time_value in (0.0, 0.1, 0.2):
            self.processor.step(np.zeros(6), 0, False, True, time_value)
        self.processor.step([0, 0, 3, 0, 0, 0], 1, False, True, 0.21)
        held = self.processor.step(np.zeros(6), 1, False, False, 0.24)
        self.assertTrue(held[6])
        stale = self.processor.step(np.zeros(6), 1, False, False, 0.28)
        self.assertFalse(stale[6])

    def test_negative_time_marks_clock_non_monotonic_and_blocks_tare(self):
        self.processor.step(np.zeros(6), 0, False, True, 1.0)
        self.processor.step(np.zeros(6), 0, False, True, 0.9)
        result = self.processor.step(np.zeros(6), 0, False, True, 2.0)
        self.assertFalse(result[5])

    def test_tare_initializes_from_arbitrary_static_six_axis_wrench(self):
        processor = HPSFT060EProcessor(
            force_sign=1.0, cutoff_hz=10.0, normal_axis=[0, 0, 1],
            gravity_wrench=np.zeros(6), calibration=np.eye(6),
            calibration_offset=np.zeros(6), tare_duration=0.2,
            minimum_tare_samples=3, stale_timeout=0.05)
        # This represents any fixed PreGrasp sensor orientation, including
        # tool gravity and electronic offset well outside the innovation gate.
        static_wrench = np.array([-14.4, 22.2, -8.6, 0.35, -0.28, 0.42])
        for time_value in (0.0, 0.1, 0.2):
            result = processor.step(
                static_wrench, 0, False, True, time_value)
        self.assertTrue(result[5])
        np.testing.assert_allclose(result[2], static_wrench, atol=1.0e-10)
        measured = processor.step(
            static_wrench, 1, False, True, 0.21)
        np.testing.assert_allclose(measured[0], np.zeros(6), atol=1.0e-10)

    def test_new_tare_after_reset_uses_new_orientation_baseline(self):
        first = np.array([0.0, 0.0, -6.0, 0.0, 0.0, 0.0])
        second = np.array([-6.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        for time_value in (0.0, 0.1, 0.2):
            self.processor.step(first, 0, False, True, time_value)
        # Rising reset represents leaving and re-entering PreGrasp.
        for index, time_value in enumerate((1.0, 1.1, 1.21)):
            result = self.processor.step(
                second, 0, index == 0, True, time_value)
        self.assertTrue(result[5])
        np.testing.assert_allclose(result[2], second, atol=1.0e-10)

    def test_tare_waits_for_continuously_stable_bias_rate(self):
        processor = HPSFT060EProcessor(
            force_sign=-1.0, cutoff_hz=10.0, normal_axis=[0, 0, 1],
            gravity_wrench=np.zeros(6), calibration=np.eye(6),
            calibration_offset=np.zeros(6), tare_duration=0.2,
            minimum_tare_samples=3, stale_timeout=0.05,
            tare_stability_rate_limits=[0.01, 0.01, 0.01,
                                        0.001, 0.001, 0.001],
            tare_stability_hold_time=0.1)
        processor.step(np.zeros(6), 0, False, True, 0.0)
        processor.x_hat[1, 2] = 0.05
        result = processor.step(np.zeros(6), 0, False, True, 0.2)
        self.assertFalse(result[5])
        processor.x_hat[1, :] = 0.0
        processor.step(np.zeros(6), 0, False, True, 0.25)
        result = processor.step(np.zeros(6), 0, False, True, 0.35)
        self.assertTrue(result[5])


if __name__ == "__main__":
    unittest.main()
