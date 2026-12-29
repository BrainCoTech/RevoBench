"""Offline acceptance checks for a free refill in the moving stapler."""

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd
from scipy.spatial.transform import Rotation

from revobench.appliances import Stapler


class Refill(unittest.TestCase):
    def setUp(self):
        # Use a translated, yawed bed so that a world-space check cannot pass.
        self.frame = Rotation.from_euler("z", 33, degrees=True)
        self.rail = np.r_[0.017, 0.584, 0.8225, self.frame.as_quat()]

    def verify(self, xyz=(31.2, 0, 21.8), rpy=(0, 0, 0), cover=0, support=0.155, hand=0):
        pos = self.rail[:3] + self.frame.apply(np.array(xyz) / 1000)
        turn = self.frame * Rotation.from_euler("xyz", rpy, degrees=True)
        strip = np.r_[pos, turn.as_quat()]
        return Stapler.verify_refill(self.rail, strip, np.deg2rad(cover), support, hand)

    def test_centered_and_near_wall(self):
        fit = self.verify()
        self.assertAlmostEqual(fit["side_margin_mm"], 0.6)
        self.assertAlmostEqual(fit["end_margin_mm"], 2.8)
        self.assertAlmostEqual(fit["floor_error_mm"], 0)
        for y in (-0.59, 0.59):
            self.verify(xyz=(31.2, y, 21.8))

    def test_empty_or_unsupported_magazine(self):
        with self.assertRaises(RuntimeError):
            self.verify(xyz=(42, -105, 0))
        with self.assertRaises(RuntimeError):
            self.verify(support=0)
        with self.assertRaises(RuntimeError):
            self.verify(hand=0.2)

    def test_straddled_wall_or_stop(self):
        for pos in ((31.2, -0.61, 21.8), (31.2, 0.61, 21.8), (28, 0, 21.8), (35, 0, 21.8)):
            with self.subTest(pos=pos), self.assertRaises(RuntimeError):
                self.verify(xyz=pos)
        # The centre fits, but the ends of this yawed strip clip both walls.
        with self.assertRaises(RuntimeError):
            self.verify(rpy=(0, 0, 1.3))

    def test_not_level_or_upside_down(self):
        for rpy in ((2, 0, 0), (0, 0.5, 0), (180, 0, 0)):
            with self.subTest(rpy=rpy), self.assertRaises(RuntimeError):
                self.verify(rpy=rpy)
        with self.assertRaises(RuntimeError):
            self.verify(xyz=(31.2, 0, 30.35))

    def test_unclosed_cover(self):
        for angle in (-2, 2, 45, 116):
            with self.subTest(angle=angle), self.assertRaises(RuntimeError):
                self.verify(cover=angle)

    def test_grip_requires_opposing_contacts_on_the_same_part(self):
        task = Stapler.__new__(Stapler)
        task.loads = {
            ("right_thumb_DIP_Link", "staple_strip"): 0.6,
            ("right_index_DIP_Link", task.lid): 0.4,
        }
        with self.assertRaises(RuntimeError):
            task.check_grip("right", "staple_strip")
        task.loads["right_middle_DIP_Link", "staple_strip"] = 0.4
        task.check_grip("right", "staple_strip")
        del task.loads["right_thumb_DIP_Link", "staple_strip"]
        with self.assertRaises(RuntimeError):
            task.check_grip("right", "staple_strip")

    def test_retention_detects_a_transient_loss_of_support(self):
        task = Stapler.__new__(Stapler)
        task.close_cover = lambda sim: iter(())
        task.loads = {}
        task.angle = lambda: 0.0
        strip = np.r_[self.rail[:3] + self.frame.apply([0.0312, 0, 0.0218]), self.rail[3:]]
        task.poses = lambda: (self.rail, strip)
        task.sample = MagicMock()

        def hold(home, ticks, label):
            for i in range(ticks):
                task.support = 0.0 if i == 15 else 0.155
                yield label

        sim = MagicMock()
        sim.move = hold
        with self.assertRaisesRegex(RuntimeError, "magazine floor"):
            list(task.run(sim, 2))
        self.assertEqual(task.sample.call_count, 16)

    def test_mt_tracks_both_moving_parts_and_free_strip(self):
        modules = {"omni": MagicMock(), "torch": MagicMock(), "revobench.contact": MagicMock()}
        with patch.dict("sys.modules", modules):
            from revobench.tactile import Touch

        scene = Path(__file__).resolve().parents[1] / "src/revobench/scenes/open_stapler.usda"
        touch = Touch.__new__(Touch)
        touch.stage = Usd.Stage.Open(str(scene))
        touch.menu = MagicMock()
        touch.reset()
        left, right = touch.targets[Stapler.target]
        self.assertEqual([p.GetName() for p in left], [Stapler.base, Stapler.lid])
        self.assertEqual(right[0], left[1])
        self.assertEqual(str(right[1].GetPath()), "/World/staple_strip")
