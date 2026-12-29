"""Offline checks for the coffee skill and its measured bayonet sequence."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from revobench.coffee import RATE, STAGES, SUBSTEPS, Coffee, trajectory, verify_bayonet


class CoffeeController(unittest.TestCase):
    def test_reach_return_and_dwell(self):
        home = np.tile(
            [
                1.83,
                -1.12,
                -1.83,
                -2.05,
                0,
                0.23,
                0,
                0.35,
                0.28,
                0.1,
                0.13,
                0.08,
                *([0, 0.23, 0.28, 0.11] * 4),
            ],
            (2, 1),
        )
        phases = list(trajectory(home))
        self.assertEqual(len(phases), len(STAGES))
        commands = np.concatenate(phases)
        self.assertEqual(commands.shape[1:], (2, 28))
        self.assertTrue(np.isfinite(commands).all())
        speed = np.abs(np.diff(commands, axis=0)) * RATE / SUBSTEPS
        self.assertLess(speed.max(), 2)
        self.assertTrue((speed.max(axis=0) > 0).any(axis=1).all())
        self.assertGreaterEqual(len(phases[-1]) * SUBSTEPS, RATE * 1.5)
        self.assertTrue((phases[-1] == home).all())
        self.assertEqual(Coffee.target, "handle")
        self.assertEqual(Coffee.robot, "tabletop_revotron")

    def test_substeps_only_command_robot_joints(self):
        task = Coffee.__new__(Coffee)
        task.part = 0
        task.start = np.zeros((2, 28))
        target = np.arange(56).reshape(2, 28) * 0.01
        ids = np.arange(56)[::-1].reshape(2, 28)
        hand = Mock()
        task.sim = SimpleNamespace(target=target, ids=ids, hand=hand)
        task.sample = Mock()
        for _ in range(SUBSTEPS):
            task.before_step()
        self.assertEqual(task.sample.call_count, SUBSTEPS - 1)
        calls = hand.set_dof_position_targets.call_args_list
        self.assertEqual(len(calls), SUBSTEPS)
        for step, call in enumerate(calls, 1):
            np.testing.assert_allclose(call.args[0][0, ids], target * step / SUBSTEPS)


class BayonetAcceptance(unittest.TestCase):
    def setUp(self):
        # Synthetic measurements in metres, xyzw and newtons.
        self.stages = np.repeat(STAGES, [120] * 9 + [720])
        n = len(self.stages)
        self.poses = np.zeros((n, 7))
        self.poses[:, :3] = [0.035, 0.55, 1.0925]
        self.poses[:, 6] = 1
        self.turn("Unlocking", np.linspace(0, 50, 120))
        for stage in ("Lowering", "Aligning", "Inserting"):
            self.turn(stage, 50)
        self.turn("Locking", np.linspace(50, 0, 120))
        self.poses[self.stages == "Lowering", 2] -= np.linspace(0, 0.06, 120)
        self.poses[self.stages == "Aligning", 2] -= 0.06
        self.poses[self.stages == "Inserting", 2] -= np.linspace(0.06, 0, 120)
        self.touching = np.isin(self.stages, STAGES[1:7])
        self.grip = np.zeros((n, 5))
        self.grip[self.touching, :3] = [3, 8, 5]
        self.bearing = np.where(np.isin(self.stages, STAGES[3:6]), 0.0, 4.23)

    def turn(self, stage, degrees):
        self.poses[self.stages == stage, 3:] = Rotation.from_euler(
            "z", degrees, degrees=True
        ).as_quat()

    def verify(self):
        return verify_bayonet(self.stages, self.poses, self.grip, self.touching, self.bearing)

    def test_detach_and_hang(self):
        result = self.verify()
        self.assertAlmostEqual(result["unlock_deg"], 50)
        self.assertAlmostEqual(result["drop_mm"], 60)
        self.assertAlmostEqual(result["relock_deg"], 0)
        self.assertEqual(result["hanging_drift_mm"], 0)

    def test_partial_unlock(self):
        self.turn("Unlocking", 30)
        with self.assertRaisesRegex(RuntimeError, "Incomplete unlock"):
            self.verify()

    def test_turn_without_separation(self):
        self.poses[:, 2] = 1.0925
        with self.assertRaisesRegex(RuntimeError, "still attached"):
            self.verify()

    def test_contact_at_bottom(self):
        self.bearing[self.stages == "Aligning"] = 1
        with self.assertRaisesRegex(RuntimeError, "still attached"):
            self.verify()

    def test_twist_while_detached(self):
        self.turn("Aligning", 20)
        with self.assertRaisesRegex(RuntimeError, "alignment"):
            self.verify()

    def test_snag_on_insertion(self):
        self.poses[self.stages == "Inserting", 2] -= 0.012
        with self.assertRaisesRegex(RuntimeError, "missed entry"):
            self.verify()

    def test_unlocked_at_release(self):
        self.turn("Locking", 48)
        with self.assertRaisesRegex(RuntimeError, "relock"):
            self.verify()

    def test_missing_grasp(self):
        self.grip[self.stages == "Lowering"] = 0
        with self.assertRaisesRegex(RuntimeError, "handle contact"):
            self.verify()

    def test_relock_before_insertion(self):
        self.stages[self.stages == "Inserting"] = "Locking"
        with self.assertRaisesRegex(RuntimeError, "out-of-order"):
            self.verify()

    def test_incomplete_settling_window(self):
        with self.assertRaisesRegex(RuntimeError, "too short"):
            verify_bayonet(
                self.stages[:-1],
                self.poses[:-1],
                self.grip[:-1],
                self.touching[:-1],
                self.bearing[:-1],
            )

    def test_invalid_pose_in_middle_of_motion(self):
        self.poses[402, 5] = np.nan
        with self.assertRaisesRegex(RuntimeError, "Invalid filter trace"):
            self.verify()

    def test_supported_after_release(self):
        self.touching[-1] = True
        with self.assertRaisesRegex(RuntimeError, "still supporting"):
            self.verify()

    def test_drift_even_if_final_pose_recovers(self):
        self.poses[-100, 2] -= 0.003
        with self.assertRaisesRegex(RuntimeError, "Unstable lock"):
            self.verify()

    def test_no_load_on_grouphead(self):
        self.bearing[-720:] = 0
        with self.assertRaisesRegex(RuntimeError, "bearing"):
            self.verify()
