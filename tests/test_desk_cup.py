"""The lid starts on the cup and both loose utensils must be released in the tray."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

with patch.dict(sys.modules, {"revobench.physics": MagicMock()}):
    from revobench.desk_cup import SEATS, DeskCup

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class TeaService(unittest.TestCase):
    def test_visible_targets_and_free_lid(self):
        physics = Usd.Stage.Open(str(ROOT / "models/desk_cup_physics.usdc"))
        display = Usd.Stage.Open(str(ROOT / "scenes/desk_cup.usda"))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in physics.Traverse()))
        for name in DeskCup.targets:
            self.assertTrue(display.GetPrimAtPath("/World/Objects/" + name))
        for name in ("scoop", "lid", "tea_tray"):
            body = physics.GetPrimAtPath("/" + name)
            visible = display.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
            self.assertEqual(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(visible).GetLocalTransformation(),
            )
        bounds = UsdGeom.BBoxCache(0, ["default"])
        cup, lid = (
            bounds.ComputeWorldBound(physics.GetPrimAtPath(p)).ComputeAlignedRange()
            for p in ("/cup", "/lid")
        )
        self.assertLess(abs(lid.GetMin()[2] - cup.GetMax()[2]), 0.002)
        for i in (0, 1):
            self.assertLess(lid.GetMin()[i], cup.GetMin()[i])
            self.assertGreater(lid.GetMax()[i], cup.GetMax()[i])

    def test_wrong_compartment_and_hand_support_block_hanging(self):
        task = DeskCup.__new__(DeskCup)
        task.initial = np.array([0.31, 0.619, 0.8225])
        points = [task.initial + seat for seat in SEATS] + [task.initial]
        task.position = lambda i: (points[i], Rotation.identity())
        forces = np.array([[0.19, 0.0, 0.0, 0.0, 0.0], [0.31, 0.0, 0.0, 0.0, 0.0]])
        task.forces = lambda: forces
        task.check_tray(2)
        forces[1, 3] = 0.2
        with self.assertRaises(RuntimeError):
            task.check_tray(2)
        forces[1, 3] = 0
        points[0], points[1] = points[1], points[0]
        with self.assertRaises(RuntimeError):
            task.check_tray(2)
