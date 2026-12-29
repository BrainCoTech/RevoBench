"""Mechanical invariants and failure cases for the hammer skill."""

import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench import hammer
from revobench.hammer_checks import RATE, face_contact, strikes

ROOT = Path(hammer.__file__).parent


class HammerAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Usd.Stage.Open(str(ROOT / "scenes/hammer.usda"))
        cls.physics = Usd.Stage.Open(str(ROOT / "models/hammer_physics.usdc"))

    def test_skill_buttons(self):
        self.assertEqual(hammer.Hammer.actions, ("Pick Up Hammer", "Drive Nail"))

    def test_matching_meshes(self):
        cache = UsdGeom.XformCache()

        def meshes(root):
            return {
                str(p.GetPath().MakeRelativePath(root.GetPath())): p
                for p in Usd.PrimRange(root)
                if p.IsA(UsdGeom.Mesh)
            }

        for obj, count in (("hammer", 1), ("nail_board", 21)):
            body = meshes(self.physics.GetPrimAtPath("/" + obj))
            visible = meshes(
                self.scene.GetPrimAtPath(f"/World/Objects/hammer_pair_{obj}/Model")
            )
            self.assertEqual(len(body), count)
            self.assertEqual(body.keys(), visible.keys())
            for path, mesh in body.items():
                with self.subTest(path=path):
                    self.assertEqual(
                        cache.GetLocalToWorldTransform(mesh),
                        cache.GetLocalToWorldTransform(visible[path]),
                    )
                    for attr in ("points", "faceVertexIndices", "faceVertexCounts"):
                        self.assertEqual(
                            mesh.GetAttribute(attr).Get(),
                            visible[path].GetAttribute(attr).Get(),
                        )
                    self.assertTrue(
                        UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get()
                    )
                    self.assertEqual(
                        UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get(),
                        "convexDecomposition" if obj == "hammer" else "convexHull",
                    )
                    self.assertEqual(
                        mesh.GetAttribute("physxCollision:restOffset").Get(), 0
                    )
                    self.assertAlmostEqual(
                        mesh.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                    )

    def test_free_board_and_passive_guide(self):
        for name, mass in (
            ("/hammer", 0.6),
            ("/nail_board/board", 1.74),
            ("/nail_board/nail", 0.04),
        ):
            prim = self.physics.GetPrimAtPath(name)
            body = UsdPhysics.RigidBodyAPI(prim)
            self.assertTrue(body.GetRigidBodyEnabledAttr().Get())
            self.assertFalse(body.GetKinematicEnabledAttr().Get())
            self.assertEqual(
                prim.GetAttribute("physxRigidBody:disableGravity").Get(), False
            )
            self.assertAlmostEqual(UsdPhysics.MassAPI(prim).GetMassAttr().Get(), mass)
            self.assertEqual(prim.GetAttribute("physxContactReport:threshold").Get(), 0)
        (prim,) = [p for p in self.physics.Traverse() if p.IsA(UsdPhysics.Joint)]
        joint = UsdPhysics.PrismaticJoint(prim)
        self.assertEqual(joint.GetAxisAttr().Get(), "Z")
        self.assertAlmostEqual(joint.GetLowerLimitAttr().Get(), -0.07)
        self.assertEqual(joint.GetUpperLimitAttr().Get(), 0)
        self.assertFalse(prim.HasAPI(UsdPhysics.DriveAPI, "linear"))
        for key, expected in (
            ("staticFrictionEffort", 8),
            ("dynamicFrictionEffort", 5),
            ("viscousFrictionCoefficient", 3),
        ):
            self.assertEqual(
                prim.GetAttribute("physxJointAxis:linear:" + key).Get(), expected
            )

    def test_shank_and_tip_clear_the_stock_throughout_the_stroke(self):
        board = self.physics.GetPrimAtPath("/nail_board/board")
        nail = self.physics.GetPrimAtPath("/nail_board/nail")
        points = np.asarray(nail.GetChild("shank").GetAttribute("points").Get())
        radius = np.linalg.norm(points[:, :2], axis=1).max()
        self.assertGreater(radius, 0.003)
        sole = board.GetChild("sole")
        floor = np.asarray(sole.GetAttribute("points").Get())[:, 2].max()
        for section in board.GetChildren():
            if section != sole:
                # A separating plane must exist even at the middle of each flat.
                xy = np.asarray(section.GetAttribute("points").Get())[:, :2]
                i = int(section.GetName().split("_")[-1])
                angle = i * np.pi / 8
                self.assertGreater((xy @ [np.cos(angle), np.sin(angle)]).min(), radius)
        tip = (
            nail.GetAttribute("xformOp:translate").Get()[2]
            - board.GetAttribute("xformOp:translate").Get()[2]
        )
        self.assertGreater(tip + points[:, 2].min() - 0.070, floor)


class StrikeChecks(unittest.TestCase):
    """Alter a single measured channel at a time, keeping the final depth."""

    def setUp(self):
        n = 800
        self.a, self.b = 200, 570
        self.depth = np.zeros(n)
        self.force = np.zeros(n)
        self.face = np.zeros((n, 3))
        self.face[:, 2] = 0.13
        pitch = np.full(n, 26.0)
        for start in (self.a, self.b):
            self.depth += np.clip((np.arange(n) - start + 1) / 36, 0, 1) * 0.03
            self.force[start : start + 36] = 7
            self.force[start] = 20
            self.face[start - 81 : start, 2] = np.linspace(0.13, 0, 81)
            self.face[start : start + 36, 2] = 0
            pitch[start - 81 : start + 1] = np.linspace(26, 0, 82)
        self.top = np.zeros_like(self.face)
        self.top[:, 2] = -self.depth
        self.face += self.top
        self.palm = Rotation.from_euler("y", pitch, degrees=True).as_quat()
        self.loads = np.full((n, 5), 3.0)
        self.valid = np.ones(n, dtype=bool)

    def check(self):
        return strikes(
            self.depth,
            self.force,
            self.face,
            self.top,
            self.palm,
            self.loads,
            self.valid,
        )

    def test_two_blows(self):
        first, second = self.check()
        self.assertAlmostEqual(first["travel_mm"], 30)
        self.assertAlmostEqual(second["loaded_mm"], 30)
        self.assertAlmostEqual(second["impulse_ns"], (20 + 35 * 7) / RATE)

    def test_no_blow(self):
        self.force.fill(0)
        with self.assertRaisesRegex(RuntimeError, "No hammer impact"):
            self.check()

    def test_slow_press(self):
        self.face[self.a - 5 : self.a, 2] *= 0.05
        with self.assertRaisesRegex(RuntimeError, "Slow press"):
            self.check()

    def test_sustained_pressure(self):
        self.force[self.a : self.a + 100] = 7
        with self.assertRaisesRegex(RuntimeError, "Sustained pressure"):
            self.check()

    def test_glancing_blow(self):
        self.face[:, 0] = 0.014
        with self.assertRaisesRegex(RuntimeError, "Glancing"):
            self.check()

    def test_handle_or_shank_contact(self):
        origin = np.zeros(3)
        normal = np.array([0, 0, -1])
        self.assertTrue(face_contact(origin, normal, origin, normal, origin))
        self.assertFalse(face_contact(origin, normal, [0.21, 0, 0], normal, origin))
        self.assertFalse(face_contact(origin, normal, origin, normal, [0, 0, 0.02]))
        self.valid[self.b] = False
        with self.assertRaisesRegex(RuntimeError, "outside the striking face"):
            self.check()

    def test_nail_slides_before_contact(self):
        self.depth[: self.a] = 0.009
        with self.assertRaisesRegex(RuntimeError, "before impact"):
            self.check()

    def test_coasting_during_contact_gaps(self):
        self.force[self.a + 1 : self.a + 8] = 0
        with self.assertRaisesRegex(RuntimeError, "not coupled"):
            self.check()

    def test_coasting_after_release(self):
        self.depth[-100:] += np.linspace(0, 0.01, 100)
        with self.assertRaisesRegex(RuntimeError, "coasted"):
            self.check()

    def test_translation_only(self):
        self.palm[:] = self.palm[0]
        with self.assertRaisesRegex(RuntimeError, "wrist rotation"):
            self.check()

    def test_unloaded_ring_finger(self):
        self.loads[:, 3] = 0
        with self.assertRaisesRegex(RuntimeError, "power grip"):
            self.check()
