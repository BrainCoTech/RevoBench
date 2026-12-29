"""Geometric acceptance checks for a loose rollerball in the divided caddy."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from revobench.insert_pen import check_seating, check_stand


class InsertPenTest(unittest.TestCase):
    def setUp(self):
        self.stand = Rotation.from_euler("z", 31, degrees=True)
        self.holder = np.r_[0.23, 0.50, 0.8225, self.stand.as_quat()]

    def pen(self, xy=(-17.1, -17.1), height=8, angle=-90):
        # Construct the rigid frame independently of the controller. Its origin
        # is 8 mm below the shaft and the crown is at the negative end of X.
        rotation = self.stand * Rotation.from_euler("y", angle, degrees=True)
        cap = self.holder[:3] + self.stand.apply([*xy, height]) / 1000
        origin = cap - rotation.apply([-0.073, -0.0002, 0.008])
        return np.r_[origin, rotation.as_quat()]

    def test_seated_in_holder_coordinates(self):
        check_seating(self.pen(), self.holder)
        check_seating(self.pen((-21, -17), height=8.9, angle=-82), self.holder)

    def test_other_wells_and_dividers(self):
        for xy in ((17.1, -17.1), (-17.1, 17.1), (17.1, 17.1), (0, 0), (-32, -17)):
            with self.subTest(xy=xy), self.assertRaises(RuntimeError):
                check_seating(self.pen(xy), self.holder)

    def test_wrong_end_or_tilt(self):
        for angle in (90, 0, -55):
            with self.subTest(angle=angle), self.assertRaises(RuntimeError):
                check_seating(self.pen(angle=angle), self.holder)

    def test_cap_in_slot_but_shaft_crosses_divider(self):
        with self.assertRaises(RuntimeError):
            check_seating(self.pen((-12, -17), height=9, angle=-81), self.holder)

    def test_not_on_floor(self):
        for height in (0, 15, 86, 120):
            with self.subTest(height=height), self.assertRaises(RuntimeError):
                check_seating(self.pen(height=height), self.holder)

    def test_stationary_but_tipped_holder(self):
        tipped = np.tile(self.holder, (4, 1))
        tipped[0, 3:] = Rotation.from_euler("x", 5, degrees=True).as_quat()
        with self.assertRaisesRegex(RuntimeError, "Holder tipped"):
            check_stand(tipped, tipped.copy())

    def test_undisturbed_neighbors(self):
        initial = np.array(
            [
                self.holder,
                [0.2428, 0.4829, 0.8307, 0, 0.1045, 0, 0.9945],
                [0.2157, 0.5171, 0.8314, -0.0958, 0, 0.9954, 0],
                [0.2471, 0.5142, 0.8314, -0.0616, 0.0616, 0.7044, 0.7044],
            ]
        )
        settled = initial.copy()
        settled[:, 2] -= 0.0002
        settled[2, 3:] *= -1  # Equivalent quaternion.
        check_stand(settled, initial)
        for i in range(4):
            moved = settled.copy()
            moved[i, 0] += 0.003
            with self.subTest(body=i, change="position"), self.assertRaises(RuntimeError):
                check_stand(moved, initial)
            tipped = settled.copy()
            tilt = Rotation.from_euler("x", 3, degrees=True)
            tipped[i, 3:] = (tilt * Rotation.from_quat(tipped[i, 3:])).as_quat()
            with self.subTest(body=i, change="tilt"), self.assertRaises(RuntimeError):
                check_stand(tipped, initial)
