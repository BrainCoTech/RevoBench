"""A successful drive needs one loaded, forward engagement at 480 Hz."""

import unittest

import numpy as np

from revobench.fasten_screw_checks import verify_drive


def stroke():
    """Four turns in two seconds, bracketed by switch closure and release."""
    n = 960
    data = np.zeros((n + 2, 11))
    data[:, 0] = np.arange(1, n + 3)
    data[1:-1, 1] = 1
    data[:-1, 2] = 2.4
    data[1:-1, 3:6] = [3, 10, -4 * np.pi]
    turns = np.minimum(np.arange(n + 2), n) * 4 / n
    # Joint encoders wrap as the bit and screw rotate past their zero marks.
    data[:, 6:8] = np.angle(np.exp(-2j * np.pi * turns))[:, None]
    data[:, 8] = 6 * turns
    data[:, 9:11] = [4.0, 0.2]
    return data


class FastenScrewTests(unittest.TestCase):
    def test_forward_with_wrapped_encoders(self):
        result = verify_drive(stroke())
        self.assertEqual(result["coupled_steps"], 960)
        self.assertAlmostEqual(result["coupled_turns"], 4)
        self.assertAlmostEqual(result["coupled_feed_mm"], 24)

    def test_trigger_without_engagement(self):
        data = stroke()
        data[:, 4:] = 0
        with self.assertRaises(RuntimeError):
            verify_drive(data)

    def test_spinning_out_of_mesh(self):
        data = stroke()
        data[:, 4] = 0
        data[:, 7:9] = 0
        with self.assertRaises(RuntimeError):
            verify_drive(data)

    def test_driver_pulled_out_mid_turn_despite_good_totals(self):
        for column, value in [(9, -1.0), (10, 2.5), (4, 0)]:
            with self.subTest(column=column):
                data = stroke()
                data[300:310, column] = value
                with self.assertRaises(RuntimeError):
                    verify_drive(data)

    def test_reverse_or_stalled_spindle(self):
        for column in (5, 6, 7):
            with self.subTest(column=column):
                data = stroke()
                data[:, column] *= -1
                with self.assertRaises(RuntimeError):
                    verify_drive(data)
        data = stroke()
        data[:, 6] = 0
        with self.assertRaises(RuntimeError):
            verify_drive(data)

    def test_independent_peaks_do_not_prove_engagement(self):
        for column in (2, 3, 4, 5):
            with self.subTest(column=column):
                data = stroke()
                # Keep the exact peak of each signal and the final screw pose.
                data[2:-1, column] = 0
                with self.assertRaises(RuntimeError):
                    verify_drive(data)

    def test_feed_cannot_be_banked_or_applied_after_rotation(self):
        for start, end in [(210, 222), (1, 960)]:
            with self.subTest(start=start):
                data = stroke()
                data[start:end, 8] = data[start - 1, 8]
                with self.assertRaises(RuntimeError):
                    verify_drive(data)

    def test_missing_substep_or_bad_sensor(self):
        data = stroke()
        with self.assertRaises(RuntimeError):
            verify_drive(np.delete(data, 125, axis=0))
        data[125, 4] = np.nan
        with self.assertRaises(RuntimeError):
            verify_drive(data)
