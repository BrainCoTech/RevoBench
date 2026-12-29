"""Geometric and release checks for the free kettle lid, without starting Kit."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from revobench.appliances import Kettle
from revobench.kettle_lid import verify_parked, verify_rest, verify_seat


def pose(x, y, z, *, tilt=0, yaw=0):
    quat = Rotation.from_euler("ZY", [yaw, tilt], degrees=True).as_quat()
    return np.array([x, y, z, *quat])


class KettleLid(unittest.TestCase):
    def setUp(self):
        self.base = pose(0.013608, 0.6026558, 0.8225)
        self.lid = pose(0.013608, 0.6026558, 0.9695)

    def test_skill_interface(self):
        self.assertEqual(Kettle.actions, ("Lift Lid", "Lower Lid"))
        self.assertEqual(Kettle.target, "kettle")
        self.assertEqual(Kettle.robot, "tabletop_revotron")

    def test_flush_seat_follows_kettle_across_yaw_wrap(self):
        base = pose(0.08, 0.61, 0.8225, yaw=179.8)
        lid = pose(0.08, 0.61, 0.9695, yaw=-179.7)
        result = verify_seat(base, lid)
        self.assertEqual(result["seated_sectors"], 64)
        self.assertAlmostEqual(result["max_gap_mm"], 0)
        self.assertAlmostEqual(result["yaw_error_deg"], 0.5)

    def test_key_outside_notch(self):
        for yaw in (-3, 3, 90, 180):
            with self.subTest(yaw=yaw), self.assertRaisesRegex(RuntimeError, "key"):
                verify_seat(self.base, pose(*self.lid[:3], yaw=yaw))

    def test_shift_and_yaw_combine_to_foul_key(self):
        # Each error fits on its own. Together they put one edge past the notch.
        shifted = self.lid.copy()
        shifted[1] += 0.0012
        verify_seat(self.base, shifted)
        verify_seat(self.base, pose(*self.lid[:3], yaw=1.5))
        with self.assertRaisesRegex(RuntimeError, "notch"):
            verify_seat(self.base, pose(*shifted[:3], yaw=1.5))

    def test_skirt_hangup_and_partial_seat(self):
        for dx, dz, tilt in (
            (0.0024, 0, 0),
            (0, 0.0055, 0),
            (0, 0, 1.2),
            (0, 0.0002, 0.2),  # Centre within tolerance but one edge lifted.
            (-0.0015, 0, 0),  # No flange above the narrow brass land.
        ):
            x, y, z = self.lid[:3]
            with self.subTest(dx=dx, dz=dz, tilt=tilt), self.assertRaises(RuntimeError):
                verify_seat(self.base, pose(x + dx, y, z + dz, tilt=tilt))

    def test_clearance_includes_whole_flange_and_upright_support(self):
        result = verify_parked(self.base, pose(0.245, 0.465, 0.8325, yaw=-20))
        self.assertGreater(result["distance_mm"], 260)
        x, y = self.base[:2]
        for dx, z, tilt in ((0.09, 0.8325, 0), (0.24, 0.85, 0), (0.24, 0.8325, 3)):
            with self.subTest(dx=dx, z=z, tilt=tilt), self.assertRaises(RuntimeError):
                verify_parked(self.base, pose(x + dx, y, z, tilt=tilt))

    def test_rest_checks_all_720_substeps(self):
        samples = np.tile(self.lid, (720, 1))
        self.assertEqual(verify_rest(samples, parked=False)["rest_steps"], 720)
        with self.assertRaises(RuntimeError):
            verify_rest(samples[:-1], parked=False)
        for index in (123, 467):
            samples[index, 0] += 0.0005
            with self.assertRaises(RuntimeError):
                verify_rest(samples, parked=False)
            samples[index] = self.lid
        samples[250] = pose(*self.lid[:3], yaw=1)
        with self.assertRaises(RuntimeError):
            verify_rest(samples, parked=False)


if __name__ == "__main__":
    unittest.main()
