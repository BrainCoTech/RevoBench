"""Check the pail's mass properties and the contact surface of the hinged bail."""

import unittest
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class BucketAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = Usd.Stage.Open(str(ROOT / "models/lift_bucket_physics.usdc"))
        cls.view = Usd.Stage.Open(str(ROOT / "scenes/lift_bucket.usda"))

    def test_free_bail_has_explicit_mass_and_inertia(self):
        joints = [p for p in self.sim.Traverse() if p.IsA(UsdPhysics.Joint)]
        self.assertEqual(len(joints), 1)
        joint = UsdPhysics.RevoluteJoint(joints[0])
        self.assertEqual(joint.GetBody0Rel().GetTargets(), ["/bucket/base"])
        self.assertEqual(joint.GetBody1Rel().GetTargets(), ["/bucket/link_0"])
        for part, kg in (("base", 0.360), ("link_0", 0.045)):
            with self.subTest(part=part):
                body = self.sim.GetPrimAtPath("/bucket/" + part)
                self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
                mass = UsdPhysics.MassAPI(body)
                self.assertAlmostEqual(mass.GetMassAttr().Get(), kg, places=5)
                for attr in (
                    mass.GetMassAttr(),
                    mass.GetCenterOfMassAttr(),
                    mass.GetDiagonalInertiaAttr(),
                    mass.GetPrincipalAxesAttr(),
                ):
                    self.assertTrue(attr.HasAuthoredValueOpinion())
                self.assertTrue(np.isfinite(mass.GetCenterOfMassAttr().Get()).all())
                self.assertAlmostEqual(mass.GetPrincipalAxesAttr().Get().GetLength(), 1, places=6)
                a, b, c = sorted(mass.GetDiagonalInertiaAttr().Get())
                self.assertGreater(a, 0)
                self.assertLess(c, a + b)

    def test_pail_ears_and_bail_use_the_rendered_meshes(self):
        cache = UsdGeom.XformCache()
        for name in ("base", "link_0"):
            model = self.view.GetPrimAtPath(f"/World/Objects/bucket/Model/{name}/visuals")
            body = self.sim.GetPrimAtPath(f"/bucket/{name}/collisions")
            shapes = {
                prim.GetPath().MakeRelativePath(body.GetPath()): prim
                for prim in Usd.PrimRange(body)
                if prim.HasAPI(UsdPhysics.CollisionAPI)
            }
            self.assertEqual(len(shapes), 3 if name == "base" else 1)
            for mesh in Usd.PrimRange(model):
                if not mesh.IsA(UsdGeom.Mesh):
                    continue
                part = shapes.pop(mesh.GetPath().MakeRelativePath(model.GetPath()))
                self.assertTrue(
                    Gf.IsClose(
                        cache.GetLocalToWorldTransform(mesh),
                        cache.GetLocalToWorldTransform(part),
                        1e-8,
                    )
                )
                for attr in ("points", "faceVertexCounts", "faceVertexIndices"):
                    self.assertEqual(part.GetAttribute(attr).Get(), mesh.GetAttribute(attr).Get())
                self.assertTrue(UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get())
                self.assertEqual(
                    UsdPhysics.MeshCollisionAPI(part).GetApproximationAttr().Get(),
                    "convexDecomposition",
                )
            self.assertFalse(shapes)

    def test_visible_sleeve_matches_convex_grip(self):
        sim = self.sim.GetPrimAtPath("/bucket/link_0/Grip")
        view = self.view.GetPrimAtPath("/World/Objects/bucket/Model/link_0/Grip")
        cache = UsdGeom.XformCache()
        frame = cache.GetLocalToWorldTransform(sim)
        self.assertEqual(frame, cache.GetLocalToWorldTransform(view))
        self.assertTrue(UsdPhysics.CollisionAPI(sim).GetCollisionEnabledAttr().Get())
        self.assertEqual(
            UsdPhysics.MeshCollisionAPI(sim).GetApproximationAttr().Get(), "convexHull"
        )
        self.assertFalse(view.HasAPI(UsdPhysics.CollisionAPI))
        for attr in ("points", "faceVertexCounts", "faceVertexIndices", "subdivisionScheme"):
            self.assertEqual(sim.GetAttribute(attr).Get(), view.GetAttribute(attr).Get())
        points = np.asarray([frame.Transform(p) for p in UsdGeom.Mesh(view).GetPointsAttr().Get()])
        np.testing.assert_allclose(np.ptp(points, axis=0), [0.017, 0.074, 0.017], atol=1e-6)
