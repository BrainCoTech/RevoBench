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
    def test_shared_hardcover(self):
        solids = {}
        for scene in ("open_book", "desk_books"):
            sim = Usd.Stage.Open(str(ROOT / f"models/{scene}_physics.usdc"))
            material = UsdPhysics.MaterialAPI(sim.GetPrimAtPath("/Guide"))
            self.assertAlmostEqual(material.GetStaticFrictionAttr().Get(), 0.85)
            self.assertAlmostEqual(material.GetDynamicFrictionAttr().Get(), 0.75)
            hinge = UsdPhysics.RevoluteJoint.Get(sim, "/spine")
            for pivot in (hinge.GetLocalPos0Attr(), hinge.GetLocalPos1Attr()):
                np.testing.assert_allclose(pivot.Get(), [-0.075, 0, 0])
            drive = UsdPhysics.DriveAPI(hinge.GetPrim(), "angular")
            self.assertEqual(drive.GetStiffnessAttr().Get(), 0)
            self.assertEqual(drive.GetTargetVelocityAttr().Get(), 0)
            self.assertGreater(drive.GetDampingAttr().Get(), 0)

            for name, sign in (("book", -1), ("cover", 1)):
                body = sim.GetPrimAtPath("/" + name)
                self.assertEqual(
                    {p.GetName() for p in body.GetChildren()}, {"board", "paper", "spine"}
                )
                bounds = {}
                for part in body.GetChildren():
                    key = part.GetName()
                    points = np.asarray(UsdGeom.Mesh(part).GetPointsAttr().Get())
                    # Both scenes must use exactly the same three physical solids.
                    np.testing.assert_array_equal(points, solids.setdefault((name, key), points))
                    bounds[key] = np.array([points.min(0), points.max(0)]) * 1000
                face = np.array([[-75, -100, 21], [75, 100, 24]]) * [1, 1, sign]
                np.testing.assert_allclose(bounds["board"], np.sort(face, axis=0))
                np.testing.assert_allclose(bounds["paper"][:, :2], [[-71, -96], [71, 96]])
                np.testing.assert_allclose(bounds["paper"][:, 2], sorted([0, 21 * sign]))
                np.testing.assert_allclose(bounds["spine"][:, 0], [-75, -71])

                mass = UsdPhysics.MassAPI(body)
                self.assertAlmostEqual(mass.GetMassAttr().Get(), 0.287, delta=0.002)
                center = mass.GetCenterOfMassAttr().Get()
                np.testing.assert_allclose(center, [-0.0021, 0, sign * 0.0131], atol=0.0001)
                moments = np.sort(mass.GetDiagonalInertiaAttr().Get())
                self.assertGreater(moments[0], 0)
                self.assertLess(moments[2], moments[0] + moments[1])

    def test_collision_surfaces_and_offsets(self):
        for scene in ("open_book", "desk_books"):
            sim = Usd.Stage.Open(str(ROOT / f"models/{scene}_physics.usdc"))
            display = Usd.Stage.Open(str(ROOT / f"models/{scene}.usdc"))
            for body in sim.GetPseudoRoot().GetChildren():
                if not body.HasAPI(UsdPhysics.RigidBodyAPI) or body.GetName() == "Table":
                    continue
                prefix = "/World" if body.GetName() == "Shelf" else "/World/Objects"
                for part in body.GetChildren():
                    self.assertTrue(part.HasAPI(UsdPhysics.CollisionAPI))
                    offset = part.GetAttribute("physxCollision:contactOffset").Get()
                    self.assertAlmostEqual(offset, 0.00025)
                    self.assertEqual(part.GetAttribute("physxCollision:restOffset").Get(), 0)
                    binding = part.GetRelationship("material:binding:physics")
                    self.assertEqual(binding.GetTargets(), ["/Guide"])
                    model = display.GetPrimAtPath(prefix + str(part.GetPath()))
                    for key in ("points", "faceVertexCounts", "faceVertexIndices"):
                        self.assertEqual(
                            part.GetAttribute(key).Get(), model.GetAttribute(key).Get()
                        )

    def test_grip_uses_stock_pads_and_interpolates_robot_commands(self):
        sim = MagicMock()
        sim.ids = np.arange(56).reshape(28, 2).T
        sim.target = np.zeros((2, 28))
        sim.palms.return_value = np.stack([np.eye(4)] * 2)
        task = DeskBooks(sim)
        sim.set_hand_friction.assert_not_called()
        for goal in (np.eye(2, 28), np.zeros((2, 28))):
            start, sim.target = sim.target, goal
            for sim.clock in range(8):
                task.before_step()
                command, _ = sim.hand.set_dof_position_targets.call_args.args
                expected = start + (goal - start) * (sim.clock + 1) / 8
                np.testing.assert_allclose(command[0, sim.ids], expected)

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
