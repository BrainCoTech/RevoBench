"""Check the classic load contract and physical pause gates without running a student."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src/revobench"


class BeanbagSession(unittest.TestCase):
    def setUp(self):
        modules = {
            "revobench." + name: MagicMock()
            for name in ("beanbag_policy", "beanbag_sim", "beanbag_display")
        }
        modules["revobench.beanbag_sim"].HANDS = ("right", "left")
        self.enterContext(patch.dict(sys.modules, modules))
        spec = importlib.util.spec_from_file_location("revobench.beanbag", SRC / "beanbag.py")
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.display = modules["revobench.beanbag_display"].BeanbagDisplay.return_value
        self.sim = self.module.BeanbagSim.return_value
        self.sim.surface = np.zeros((8, 3))
        self.sim.step.return_value = np.zeros((8, 15))
        self.policy = self.module.BeanbagPolicy.return_value

    def test_checkpoint_expects_camera_and_six_loads_per_hand(self):
        file = SRC / "policies/beanbag_toss/student.npz"
        with np.load(file, allow_pickle=False) as model:
            self.assertEqual(str(model["actor_condition"]), "G0V0T1")
            self.assertEqual(tuple(model["fields"]), ("observation.images.head", "normal_N"))
            self.assertGreater(model["scales"][1], 0)
            projection = model["project"].reshape(5, 56 * 2 + 5 + 12, -1)
            for hand in np.split(projection[:, -12:], 2, axis=1):
                self.assertTrue(np.all(np.linalg.norm(hand, axis=(1, 2)) > 0))
            self.assertEqual(model["targets"].shape[1], 56)

    def test_observe_before_command_and_display_after_each_step(self):
        session = self.module.Beanbag(MagicMock(), MagicMock(), "right_to_left")
        for tick in range(2):
            rgb = np.full((192, 256, 3), tick, dtype=np.uint8)
            loads = np.arange(12).reshape(2, 6) + tick
            self.sim.observe.return_value = rgb, loads

            def predict(image, normal, rgb=rgb, loads=loads, tick=tick):
                self.assertIs(image, rgb)
                self.assertIs(normal, loads)
                self.assertEqual(self.sim.step.call_count, tick)
                return np.zeros(56)

            self.policy.act.side_effect = predict
            self.assertFalse(session.step())
            self.assertEqual(self.display.show.call_count, tick + 2)
            self.assertEqual(self.policy.act.call_count, tick + 1)
            self.assertEqual(self.sim.step.call_count, tick + 1)

    def test_catch_needs_240_substeps_after_impact_and_stable_support(self):
        for src in (0, 1):
            dst = 1 - src
            rows = np.zeros((96 + 240, 15))
            rows[:48, [3 + src, 5 + src]] = 1
            rows[56:87, 2] = 0.1
            rows[96:, 0] = (2 * src - 1) * 0.2
            rows[96:, [3 + dst, 5 + dst]] = 1
            self.assertFalse(self.module._caught(rows[:-1], src))
            self.assertTrue(self.module._caught(rows, src))
            rows[-1, 3 + dst] = 0
            self.assertFalse(self.module._caught(rows, src))

    def test_table_start_distinguishes_both_hands(self):
        for hand, x in (("left", -0.04), ("right", 0.04)):
            session = self.module.Beanbag(None, None, "pickup", pickup_hand=hand)
            self.sim.reset.assert_called_with("table", (x, 0.54))
            self.assertEqual(session.side, hand)
            with self.assertRaises(ValueError):
                session.resume("left_to_right")

    def test_drop_and_robot_collision_stop_the_throw(self):
        for col, message in ((7, "Dropped beanbag"), (8, "Unexpected robot contact")):
            session = self.module.Beanbag(None, None, "left_to_right")
            rows = np.zeros((8, 15))
            rows[2, col] = 1
            self.sim.step.return_value = rows
            self.sim.observe.return_value = np.zeros((192, 256, 3)), np.zeros((2, 6))
            with self.assertRaisesRegex(RuntimeError, message):
                session.step()
            self.assertEqual(session.skill, "left_to_right")
            self.assertFalse(session.complete)
