"""Check the tabletop scene geometry and release predicates without starting Kit."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

with patch.dict(sys.modules, {"revobench.physics": MagicMock()}):
    from revobench.make_burger import CENTERS, HEIGHT, PLATE, Burger
    from revobench.open_book import READING, OpenBook

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class Tabletop(unittest.TestCase):
    def scene(self, name, task):
        display = Usd.Stage.Open(str(ROOT / f"scenes/{name}.usda"))
        sim = Usd.Stage.Open(str(ROOT / f"models/{name}_physics.usdc"))
        self.assertEqual(len(task.actions), len(task.targets))
        for key in set(task.targets):
            body = sim.GetPrimAtPath("/" + key)
            model = display.GetPrimAtPath("/World/Objects/" + key)
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
            self.assertEqual(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(model).GetLocalTransformation(),
            )
        return sim

    def test_separate_plates_and_layer_heights(self):
        sim = self.scene("make_burger", Burger)
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in sim.Traverse()))
        self.assertEqual(len(set(Burger.targets)), 6)
        origins = []
        for key, height in zip(Burger.targets, HEIGHT, strict=True):
            item = sim.GetPrimAtPath("/" + key)
            dish = sim.GetPrimAtPath(f"/{key}_dish")
            self.assertTrue(dish.GetChild("base").HasAPI(UsdPhysics.CollisionAPI))
            origin = item.GetAttribute("xformOp:translate").Get()
            np.testing.assert_allclose(origin[:2], dish.GetAttribute("xformOp:translate").Get()[:2])
            origins.append(tuple(origin[:2]))
            points = UsdGeom.Mesh(item.GetChild("shape")).GetPointsAttr().Get()
            self.assertAlmostEqual(np.ptp(np.asarray(points)[:, 2]), height)
        self.assertEqual(len(set(origins)), 6)

    def test_alignment_alone_is_insufficient(self):
        task = Burger.__new__(Burger)
        poses = np.array([[*PLATE, z, 0, 0, 0, 1] for z in CENTERS])
        task.stack = lambda n: poses[:n]
        task.support = MagicMock()
        loads = np.zeros((6, 1, 3))
        task.support.get_contact_force_matrix.return_value = loads
        tips = np.zeros((6, 2, 5))
        task.forces = lambda: tips
        loads[:, 0, 2] = 1
        task.check(poses)
        for array, index, value in (
            (loads, (2, 0, 2), 0),
            (tips, (5, 0, 1), 1),
            (poses, (4, 0), 0.03),
        ):
            with self.subTest(index=index):
                original = array[index]
                array[index] = value
                with self.assertRaises(RuntimeError):
                    task.check(poses)
                array[index] = original

    def test_passive_spine_on_angled_shelf(self):
        sim = self.scene("open_book", OpenBook)
        joints = [p for p in sim.Traverse() if p.IsA(UsdPhysics.Joint)]
        self.assertEqual(len(joints), 1)
        hinge = UsdPhysics.RevoluteJoint(joints[0])
        self.assertEqual(hinge.GetBody0Rel().GetTargets(), ["/book"])
        self.assertEqual(hinge.GetBody1Rel().GetTargets(), ["/cover"])
        self.assertEqual(hinge.GetUpperLimitAttr().Get() - hinge.GetLowerLimitAttr().Get(), 180)
        drive = UsdPhysics.DriveAPI(joints[0], "angular")
        self.assertEqual(drive.GetStiffnessAttr().Get(), 0)
        self.assertEqual(drive.GetTargetVelocityAttr().Get(), 0)
        turn = sim.GetPrimAtPath("/Shelf").GetAttribute("xformOp:orient").Get()
        self.assertNotEqual(turn.GetImaginary()[2], 0)
        self.assertEqual(turn, sim.GetPrimAtPath("/book").GetAttribute("xformOp:orient").Get())

    def test_both_halves_must_rest_on_the_table_after_opening(self):
        task = OpenBook.__new__(OpenBook)
        task.bodies = [MagicMock(), MagicMock()]
        for body, orientation in zip(task.bodies, ([0, 0, 0, 1], [0, -1, 0, 0])):
            body.get_transforms.return_value = np.array([[*READING, *orientation]])
            body.get_velocities.return_value = np.zeros((1, 6))
        task.forces = lambda: np.zeros((4, 2))
        task.support = MagicMock()
        loads = np.zeros((2, 2, 3))
        task.support.get_contact_force_matrix.return_value = loads
        loads[0, 0, 2] = 1.4
        self.assertFalse(task.settled(True))
        loads[1, 0, 2] = 0.7
        self.assertTrue(task.settled(True))
        self.assertFalse(task.settled(False))
        loads[0, 1, 2] = 0.3
        self.assertFalse(task.settled(True))
