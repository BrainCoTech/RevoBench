"""Mechanical and display invariants of the removable espresso filter."""

import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull

ASSETS = Path(__file__).resolve().parents[1] / "src/revobench"
MODEL = "/World/Objects/coffee/Model"
FILTER = "/root/E_portafilter_4"
HEAD = "/root/E_body_3/Grouphead"


class CoffeeAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = Usd.Stage.Open(str(ASSETS / "models/coffee_handle_turn_physics.usdc"))
        cls.view = Usd.Stage.Open(str(ASSETS / "scenes/coffee_handle_turn.usda"))
        cls.cache = UsdGeom.XformCache()
        cls.filter = cls.sim.GetPrimAtPath(FILTER)
        cls.pivot = cls.cache.GetLocalToWorldTransform(
            cls.sim.GetPrimAtPath(HEAD)
        ).ExtractTranslation()

    def points(self, path):
        """World-aligned millimetres about the bearing plane."""
        prim = self.sim.GetPrimAtPath(path)
        m = np.asarray(self.cache.GetLocalToWorldTransform(prim))
        xyz = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        return 1000 * (xyz @ m[:3, :3] + m[3, :3] - self.pivot)

    def test_free_filter_on_fixed_housing(self):
        for stage in (self.view, self.sim):
            self.assertEqual(UsdGeom.GetStageUpAxis(stage), "Z")
            self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1)
        bodies = [p for p in self.sim.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.assertEqual(bodies, [self.filter])
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in self.sim.Traverse()))
        rigid = UsdPhysics.RigidBodyAPI(self.filter)
        self.assertTrue(rigid.GetRigidBodyEnabledAttr().Get())
        self.assertFalse(rigid.GetKinematicEnabledAttr().Get())
        self.assertFalse(UsdGeom.Xformable(self.filter).TransformMightBeTimeVarying())
        for key, expected in [
            ("physxRigidBody:disableGravity", False),
            ("physxRigidBody:sleepThreshold", 0.0),
            ("physxContactReport:threshold", 0.0),
        ]:
            self.assertEqual(self.filter.GetAttribute(key).Get(), expected)
        self.assertAlmostEqual(
            self.points("/root/E_body_3/Foot_0_0/Pad")[:, 2].min(), -270, places=4
        )
        self.assertAlmostEqual(self.pivot[2] - 0.270, 0.8225)

    def test_mass_distribution(self):
        mass = UsdPhysics.MassAPI(self.filter)
        self.assertTrue(0.42 <= mass.GetMassAttr().Get() <= 0.50)
        np.testing.assert_allclose(
            mass.GetCenterOfMassAttr().Get(), (0, -0.02359, -0.02222), atol=1e-4
        )
        moments = np.array(mass.GetDiagonalInertiaAttr().Get())
        np.testing.assert_allclose(
            moments, [0.00018032, 0.00107490, 0.00110309], rtol=0.01
        )
        self.assertLess(moments.max(), moments.sum() / 2)
        axes = mass.GetPrincipalAxesAttr().Get()
        self.assertAlmostEqual(axes.GetLength(), 1, places=6)
        # The smallest principal moment is along the handle, not across it.
        axis = np.array(axes.Transform((1, 0, 0)))
        self.assertGreater(abs(axis[1]), 0.999)

    def test_all_contact_surfaces_are_displayed_convex_solids(self):
        display = self.view.GetPrimAtPath(MODEL)
        shapes = {
            str(p.GetPath())
            for p in self.sim.Traverse()
            if p.HasAPI(UsdPhysics.CollisionAPI)
        }
        rendered = {
            str(p.GetPath()).replace(MODEL, "/root")
            for p in Usd.PrimRange(display)
            if p.IsA(UsdGeom.Gprim)
        }
        self.assertEqual(shapes, rendered)
        for path in sorted(shapes):
            with self.subTest(path=path):
                shape = self.sim.GetPrimAtPath(path)
                visual = self.view.GetPrimAtPath(path.replace("/root", MODEL))
                self.assertTrue(visual.IsA(UsdGeom.Mesh))
                self.assertEqual(
                    UsdGeom.Imageable(visual).ComputeVisibility(), "inherited"
                )
                self.assertEqual(UsdGeom.Imageable(visual).ComputePurpose(), "default")
                self.assertFalse(visual.HasAPI(UsdPhysics.CollisionAPI))
                self.assertEqual(
                    self.cache.GetLocalToWorldTransform(shape),
                    self.cache.GetLocalToWorldTransform(visual),
                )
                for key in ("points", "faceVertexCounts", "faceVertexIndices"):
                    self.assertEqual(
                        shape.GetAttribute(key).Get(), visual.GetAttribute(key).Get()
                    )
                self.assertEqual(visual.GetAttribute("subdivisionScheme").Get(), "none")
                self.assertTrue(
                    UsdPhysics.CollisionAPI(shape).GetCollisionEnabledAttr().Get()
                )
                self.assertEqual(
                    UsdPhysics.MeshCollisionAPI(shape).GetApproximationAttr().Get(),
                    "convexHull",
                )
                self.assertAlmostEqual(
                    shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(
                    shape.GetAttribute("physxCollision:restOffset").Get(), 0.0
                )

                # A matching AABB alone would also allow a solid plug across the cup.
                points = self.points(path)
                faces = np.array(
                    visual.GetAttribute("faceVertexIndices").Get()
                ).reshape(-1, 3)
                self.assertLessEqual(
                    len(points),
                    shape.GetAttribute(
                        "physxConvexHullCollision:hullVertexLimit"
                    ).Get(),
                )
                self.assertEqual(set(faces.ravel()), set(range(len(points))))
                a, b, c = (points - points.mean(0))[faces].transpose(1, 0, 2)
                tetra = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
                self.assertGreater(tetra.min(), 0)
                self.assertAlmostEqual(
                    tetra.sum() / ConvexHull(points).volume, 1.0, places=5
                )

    def test_grip_dimensions_and_materials(self):
        grip = []
        for shape in self.sim.Traverse():
            if not shape.HasAPI(UsdPhysics.CollisionAPI):
                continue
            material, _ = UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial(
                "physics"
            )
            api = UsdPhysics.MaterialAPI(material.GetPrim())
            rubber = str(shape.GetPath()).startswith(FILTER + "/Handle/Grip_")
            self.assertAlmostEqual(
                api.GetStaticFrictionAttr().Get(), 0.95 if rubber else 0.25
            )
            self.assertAlmostEqual(
                api.GetDynamicFrictionAttr().Get(), 0.85 if rubber else 0.20
            )
            self.assertEqual(api.GetRestitutionAttr().Get(), 0)
            if rubber:
                grip.append(self.points(shape.GetPath()))
                self.assertTrue(UsdGeom.PrimvarsAPI(shape).GetPrimvar("st").HasValue())
        xyz = np.vstack(grip)
        self.assertAlmostEqual(np.ptp(xyz[:, 1]), 134, places=4)
        diameters = 2 * np.hypot(xyz[:, 0], xyz[:, 2] + 23.25)
        np.testing.assert_allclose(
            [diameters.min(), diameters.max()], [20, 24], atol=1e-4
        )
        texture = self.view.GetPrimAtPath(MODEL + "/Looks/grip/Print")
        self.assertTrue(texture.GetAttribute("inputs:file").Get().resolvedPath)

    def test_lugs_align_with_real_slots_and_rest_on_lands(self):
        def angle(xyz, offset):
            degrees = np.degrees(np.arctan2(xyz[:, 0], -xyz[:, 1]))
            return (degrees - offset + 180) % 360 - 180

        for i in range(3):
            track = f"{HEAD}/Track_{i}"
            lug = self.points(f"{FILTER}/Lug_{i}")
            land = np.vstack([self.points(f"{track}/Land_{k}") for k in range(2)])
            ramp = np.vstack([self.points(f"{track}/Ramp_{k}") for k in range(3)])
            stop = self.points(f"{HEAD}/Track_{(i + 1) % 3}/Stop_0")
            bearing = angle(lug, 120 * i)
            np.testing.assert_allclose(
                [bearing.min(), bearing.max()], [-9, 9], atol=1e-4
            )
            self.assertAlmostEqual(lug[:, 2].min() - land[:, 2].max(), 0.25, places=4)
            self.assertAlmostEqual(np.ptp(lug[:, 2]), 4.8, places=4)
            self.assertAlmostEqual(np.hypot(*lug[:, :2].T).max(), 40.5, places=4)
            self.assertAlmostEqual(np.hypot(*land[:, :2].T).min(), 34.5, places=4)
            self.assertAlmostEqual(angle(land, 120 * i).min(), -10, places=4)
            self.assertAlmostEqual(angle(land, 120 * i).max(), 10, places=4)
            self.assertAlmostEqual(ramp[ramp[:, 2] > -5, 2].min(), -1.2, places=4)
            left = angle(ramp, 120 * i).max()
            right = angle(stop, 120 * i).min()
            np.testing.assert_allclose([left, right], [37, 63], atol=1e-4)
            for gap in (bearing.min() + 50 - left, right - 50 - bearing.max()):
                self.assertTrue(2 < 34.5 * np.sin(np.radians(gap)) < 3)
        for name, degrees in [("Locked", 0), ("Insert", 50)]:
            dot = self.points(f"{HEAD}/{name}/Index/Dot")
            self.assertAlmostEqual(
                angle(dot.mean(0, keepdims=True), 0)[0], degrees, places=4
            )


if __name__ == "__main__":
    unittest.main()
