"""Check the loose marker, open bore and end conditions without starting Kit."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

with patch.dict(
    sys.modules, {name: MagicMock() for name in ("revobench.physics", "scipy.spatial.transform")}
):
    from revobench.marker_capping import MarkerCapping, in_cup, seated

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class Marker(unittest.TestCase):
    def setUp(self):
        self.up = np.array([0.0, 0.0, 1.0])
        self.axes = np.array([self.up, -self.up])
        self.points = np.array([[0.0, 0.0, 0.085], [0.0, 0.0, 0.170], [0.0, 0.0, 0.0]])

    def test_one_skill_and_three_unattached_bodies(self):
        self.assertEqual(MarkerCapping.actions, ("Cap & Store",))
        physics = Usd.Stage.Open(str(ROOT / "models/desk_pens_physics.usdc"))
        display = Usd.Stage.Open(str(ROOT / "scenes/desk_pens.usda"))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in physics.Traverse()))
        for name, mass in (("marker", 0.022), ("cap", 0.006), ("cup", 0.248)):
            obj = physics.GetPrimAtPath("/" + name)
            visible = display.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(obj.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(obj).GetKinematicEnabledAttr().Get())
            self.assertAlmostEqual(UsdPhysics.MassAPI(obj).GetMassAttr().Get(), mass)
            self.assertEqual(
                UsdGeom.Xformable(obj).GetLocalTransformation(),
                UsdGeom.Xformable(visible).GetLocalTransformation(),
            )
        # Each wall collider must lie to one side of the axis, leaving room for insertion.
        for path, prefix, inner in (
            ("/cap/shape", "tube_", 0.006),
            ("/cap/shape", "mouth_", 0.006),
            ("/cup", "wall_", 0.030),
        ):
            walls = [
                part
                for part in physics.GetPrimAtPath(path).GetChildren()
                if part.GetName().startswith(prefix)
            ]
            self.assertGreaterEqual(len(walls), 12)
            for wall in walls:
                self.assertTrue(wall.HasAPI(UsdPhysics.CollisionAPI))
                xy = np.array(UsdGeom.Mesh(wall).GetPointsAttr().Get())[:, :2]
                direction = xy.mean(axis=0)
                self.assertGreater((xy @ (direction / np.linalg.norm(direction))).min(), inner)

    def test_cap_must_cover_the_nib_and_meet_the_shoulder(self):
        self.assertTrue(seated(self.points, self.axes))
        for offset in ([0, 0, 0.018], [0.003, 0, 0], [0, 0, -0.005]):
            shifted = self.points.copy()
            shifted[1] += offset
            self.assertFalse(seated(shifted, self.axes))
        for opening in (self.up, [1.0, 0.0, 0.0]):
            self.assertFalse(seated(self.points, [self.up, np.array(opening)]))

    def test_covered_nib_with_a_gap_or_off_axis_mouth_is_not_seated(self):
        # These still enclose the tip, at more than 20 mm depth inside the bore.
        for delta in ([0, 0, 0.0018], [0.0021, 0, 0]):
            p = self.points.copy()
            p[1] += delta
            self.assertTrue(in_cup(p, self.axes, self.up))
            self.assertFalse(seated(p, self.axes))

        # Pivot the cap around a perfectly centred mouth, leaving no shoulder gap.
        angle = np.deg2rad(8)
        opening = np.array([np.sin(angle), 0, -np.cos(angle)])
        p = self.points.copy()
        p[1] = p[0] + 0.061 * self.up - 0.024 * opening
        self.assertFalse(seated(p, [self.up, opening]))

    def test_release_requires_cap_load_cup_support_and_no_hand(self):
        task = MarkerCapping.__new__(MarkerCapping)
        rot, pair, cup = MagicMock(), MagicMock(), MagicMock()
        rot.__getitem__.side_effect = lambda i: pair if isinstance(i, slice) else cup
        pair.apply.return_value = self.axes
        cup.apply.return_value = self.up
        task.poses = MagicMock(return_value=(self.points, rot))
        force = np.zeros((3, 10))
        force[1, 4], force[0, 6] = 0.05, 0.25
        task.forces = MagicMock(return_value=force)
        sim = MagicMock()
        sim.move.side_effect = lambda _, count, label: [label] * count
        self.assertEqual(list(task.finish(sim)).count("Verify"), 60)
        for row, col, value in [(1, 4, 0), (0, 6, 0), (1, 2, 0.05), (0, 7, 0.15)]:
            with self.subTest(row=row, col=col):
                old = force[row, col]
                force[row, col] = value
                with self.assertRaisesRegex(RuntimeError, "cup must support"):
                    list(task.finish(sim))
                force[row, col] = old

    def test_pen_cannot_be_outside_or_suspended(self):
        self.assertTrue(in_cup(self.points, self.axes, self.up))
        self.assertFalse(in_cup(self.points, self.axes, -self.up))
        for delta in ([0, 0, 0.023], [0.042, 0, 0]):
            shifted = self.points.copy()
            shifted[:2] += delta
            self.assertTrue(seated(shifted, self.axes))
            self.assertFalse(in_cup(shifted, self.axes, self.up))

    def test_both_pads_on_each_part(self):
        task = MarkerCapping.__new__(MarkerCapping)
        force = np.zeros((3, 10))
        task.forces = MagicMock(return_value=force)
        force[0, :2] = 0.5
        force[1, 2] = 0.5
        task.check_pinch(False)
        with self.assertRaises(RuntimeError):
            task.check_pinch(True)
        force[1, 3] = 0.5
        task.check_pinch(True)
        force[:, 4:8] = 1
        force[2, 9] = 0.8
        np.testing.assert_allclose(task.hand_load(force), [1.0, 1.0, 0.8])
