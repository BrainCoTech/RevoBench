"""Exercise the shared book assets and every physical support in the final stack."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

with patch.dict(sys.modules, {"revobench.physics": MagicMock()}):
    from revobench.desk_books import SHELF, DeskBooks

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class DeskBooksTest(unittest.TestCase):
    def test_free_books_and_open_cover(self):
        display = Usd.Stage.Open(str(ROOT / "scenes/desk_books.usda"))
        sim = Usd.Stage.Open(str(ROOT / "models/desk_books_physics.usdc"))
        for key in DeskBooks.targets:
            body = sim.GetPrimAtPath("/" + key)
            model = display.GetPrimAtPath("/World/Objects/" + key)
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
            self.assertEqual(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(model).GetLocalTransformation(),
            )
        joints = [p for p in sim.Traverse() if p.IsA(UsdPhysics.Joint)]
        self.assertEqual([str(p.GetPath()) for p in joints], ["/spine"])
        self.assertEqual(UsdPhysics.DriveAPI(joints[0], "angular").GetStiffnessAttr().Get(), 0)
        cover = sim.GetPrimAtPath("/cover")
        self.assertAlmostEqual(cover.GetAttribute("xformOp:orient").Get().GetReal(), 0)

    def test_each_layer_requires_support_after_release(self):
        task = DeskBooks.__new__(DeskBooks)
        task.book = MagicMock()
        task.book.angle.return_value = 0
        task.book.bodies = [MagicMock(), MagicMock()]
        task.bodies = [MagicMock(), MagicMock()]
        for body in task.book.bodies + task.bodies:
            body.get_velocities.return_value = np.zeros((1, 6))
        poses = np.array([[*xyz, 0, 0, 0, 1] for xyz in SHELF[[0, 0, 1, 2]]])
        task.poses = lambda: poses
        forces = np.zeros((6, 2))
        task.forces = lambda: forces
        loads = np.zeros((4, 5))
        loads[0, 0] = loads[2, 1] = loads[3, 2] = 1.8
        task.loads = lambda: loads
        task.check_stack(3)
        for row, col in ((0, 0), (2, 1), (3, 2)):
            loads[row, col] = 0
            with self.assertRaises(RuntimeError):
                task.check_stack(3)
            loads[row, col] = 1.8
        forces[3, 0] = 0.2
        with self.assertRaises(RuntimeError):
            task.check_stack(3)
