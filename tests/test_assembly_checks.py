"""Synthetic unit cases for the physical predicates. No Kit or simulation needed."""

import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from revobench.assembly_checks import evaluate, placement


def sample(index):
    if index == 0:
        phase = np.repeat(
            [1, 2, 3, 9, *range(10, 25), 9, *range(25, 42), 60],
            [178, 82, 144, 101, *([45] * 15), 49, *([45] * 17), 120],
        )
    else:
        phase = np.repeat([1, 2, 3, 30], [142, 82, 104, 93])
    n = len(phase)
    objects = np.zeros((n, 5, 7))
    objects[:, :, 0] = [-0.213, -0.076, 0.024, 0.084, 0.205]
    objects[:, :, 1:3] = [0.622, 0.8345]
    objects[:, :, 6] = 1
    objects[:, 2, 3:] = Rotation.from_euler("z", 4.5, degrees=True).as_quat()
    state = np.zeros((n, 28))
    carry = phase == 2
    roll = (phase >= 10) & (phase < 60) & (index == 0)
    if index == 0:
        # A sixth of a turn per stroke at a four millimetre pitch.
        turns = np.cumsum(roll) / (6 * 45)
        objects[:, 0, 2] = 0.881 - 0.004 * turns
        objects[:, 0, 3:] = Rotation.from_euler(
            "z", -2 * np.pi * turns[:, None]
        ).as_quat()
        for joint, peak, amplitude in [
            (16, 15, 0.1),
            (18, 16, 0.09),
            (22, 19, 0.07),
            (26, 21, 0.05),
        ]:
            state[np.flatnonzero(roll)[peak::45], joint] = amplitude
    objects[carry, (0, 2, 4)[index], 2] += 0.07
    normal = np.zeros((n, 3))
    normal[carry | roll, :2] = 1
    mt = np.zeros((n, 451))
    mt[:, 73] = mt[:, 161] = carry | roll
    return {
        "objects": objects,
        "wrist": np.tile([0.0, 0, 1, 0, 0, 0, 1], (n, 1)),
        "phase": phase,
        "mt": mt,
        "normal": normal,
        "near": normal.copy(),
        "state": state,
        "command": np.zeros_like(state),
    }, objects[-1].copy()


class AssemblyChecks(unittest.TestCase):
    def test_valid_skills_and_json_reports(self):
        for index in range(3):
            result = evaluate(index, *sample(index))
            json.dumps(result, allow_nan=False)
            self.assertTrue(result["passed"])
            self.assertEqual(result["carry_opposition_frames"], 82)
            if index == 0:
                self.assertAlmostEqual(result["from_roll_start"]["lead_mm_per_turn"], 4)
                self.assertTrue(result["from_frame_1278"]["passed"])

    def test_final_pose_checks_the_neighbours_and_plug_key(self):
        _, end = sample(1)
        for body, axis, delta in [(1, 2, 0.001), (3, 0, 0.002), (2, 2, 0.001)]:
            moved = end.copy()
            moved[body, axis] += delta
            self.assertFalse(placement(1, moved)["passed"])
        end[2, 3:] = [0, 0, 0, 1]
        self.assertFalse(placement(1, end)["passed"])
        d, end = sample(2)
        end[4, 3:] = Rotation.from_euler("z", 4, degrees=True).as_quat()
        self.assertFalse(evaluate(2, d, end)["passed"])

    def test_carry_release_drift_and_limits(self):
        for field, row, column, value in [
            ("mt", 150, 73, 0),
            ("near", 150, 1, 0),
            ("normal", 150, 0, 0),
            ("mt", -1, 73, 1),
            ("objects", -29, (4, 0), 0.207),
            ("state", 2, 8, 0.18),
            ("command", 2, 0, 0.11),
        ]:
            with self.subTest(field=field, row=row):
                d, end = sample(2)
                d[field][row][column] = value
                self.assertFalse(evaluate(2, d, end)["passed"])

    def test_nut_needs_both_pads_and_followers_in_each_stroke(self):
        d, end = sample(0)
        # Middle finger contact can assist on a carry but cannot substitute for the index on a roll.
        for row in (180, 505 + 12):
            d["mt"][row, [0, 161]] = [1, 0]
            for k in ("normal", "near"):
                d[k][row, 1:] = [0, 1]
            self.assertEqual(evaluate(0, d, end)["passed"], row == 180)
        d, end = sample(0)
        d["state"][1229:1274, 26] = 0
        self.assertFalse(evaluate(0, d, end)["passed"])

    def test_nut_rejects_arm_assistance_loaded_handoff_and_wrong_lead(self):
        for field, row, column, value in [
            ("command", 600, 2, 0.01),
            ("normal", 430, 0, 1),
            ("mt", 1180, 73, 1),
            ("wrist", 1350, 5, 0.03),
            ("objects", 1278, (0, 2), 0.875),
        ]:
            with self.subTest(field=field, row=row):
                d, end = sample(0)
                d[field][row][column] = value
                result = evaluate(0, d, end)
                self.assertFalse(result["threading_passed"])
                self.assertFalse(result["passed"])

    def test_invalid_phase_or_observation(self):
        d, end = sample(1)
        d["phase"][142] = 1
        self.assertFalse(evaluate(1, d, end)["passed"])
        d["mt"][20, 13] = np.nan
        with self.assertRaises(ValueError):
            evaluate(1, d, end)
        with self.assertRaises(ValueError):
            placement(1, end[:4])


if __name__ == "__main__":
    unittest.main()
