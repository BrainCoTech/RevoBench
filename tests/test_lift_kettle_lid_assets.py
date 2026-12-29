"""Inspect the shipped display and contact geometry without starting Isaac Sim."""

import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
MODEL = "/World/Objects/kettle/Model"
DENSITY = {"Graphite": 7850, "Steel": 7850, "Polished": 7850, "Brass": 8500, "Silicone": 1100}


def vertices(prim):
    """Link-local coordinates in mm, including any mesh transform."""
    m = np.array(UsdGeom.Xformable(prim).GetLocalTransformation())
    return 1000 * (np.asarray(prim.GetAttribute("points").Get()) @ m[:3, :3] + m[3, :3])


def faces(prim):
    return np.asarray(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)


def material(prim, purpose=""):
    return UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(purpose)[0].GetPrim()


def radius(points):
    return np.linalg.norm(points[:, :2], axis=1)


def occupies(parts, samples):
    """Membership in a union of solids, including points on a bearing face."""
    samples = np.atleast_2d(samples)
    inside = np.zeros(len(samples), dtype=bool)
    for p in parts:
        planes = ConvexHull(p).equations
        inside |= (samples @ planes[:, :3].T + planes[:, 3] < 1e-5).all(axis=1)
    return inside


class KettleAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Usd.Stage.Open(str(ROOT / "scenes/lift_kettle_lid.usda"))
        cls.view = Usd.Stage.Open(str(ROOT / "models/lift_kettle_lid.usdc"))
        cls.sim = Usd.Stage.Open(str(ROOT / "models/lift_kettle_lid_physics.usdc"))
        cls.base, cls.lid = (cls.sim.GetPrimAtPath("/kettle/" + s) for s in ("base", "link_0"))

    def test_free_bodies_and_scene_placement(self):
        for stage in (self.scene, self.view, self.sim):
            self.assertFalse(stage.GetCompositionErrors())
            self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1)
            self.assertEqual(UsdGeom.GetStageUpAxis(stage), "Z")
        for stage in (self.sim, self.view):
            for p in stage.Traverse():
                self.assertFalse(
                    p.IsA(UsdPhysics.Joint) or p.HasAPI(UsdPhysics.ArticulationRootAPI)
                )
        rigid = {str(p.GetPath()) for p in self.sim.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        self.assertEqual(rigid, {"/Table", "/kettle/base", "/kettle/link_0"})
        for body in (self.base, self.lid):
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertIs(body.GetAttribute("physics:kinematicEnabled").Get(), False)
            self.assertIs(body.GetAttribute("physxRigidBody:disableGravity").Get(), False)
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertFalse(body.GetAttribute("physxRigidBody:lockedPosAxis").Get())
            self.assertFalse(body.GetAttribute("physxRigidBody:lockedRotAxis").Get())
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
        table = cache.ComputeWorldBound(self.sim.GetPrimAtPath("/Table")).ComputeAlignedRange()
        body = cache.ComputeWorldBound(self.base).ComputeAlignedRange()
        self.assertAlmostEqual(body.GetMin()[2], table.GetMax()[2])
        np.testing.assert_allclose(
            np.array(self.lid.GetAttribute("xformOp:translate").Get())
            - self.base.GetAttribute("xformOp:translate").Get(),
            (0, 0, 0.147),
        )

    def test_visible_triangles_are_the_contact_solids(self):
        cache = UsdGeom.XformCache()
        for body in (self.base, self.lid):
            display = self.scene.GetPrimAtPath(MODEL + "/" + body.GetName())
            self.assertTrue(display)
            self.assertEqual(display.GetChildrenNames(), body.GetChildrenNames())
            for p in body.GetChildren():
                self.assertTrue(p.IsA(UsdGeom.Mesh))
                self.assertTrue(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get())
                self.assertEqual(
                    UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get(), "convexHull"
                )
                self.assertAlmostEqual(
                    p.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(p.GetAttribute("physxCollision:restOffset").Get(), 0)
                xyz = vertices(p)
                limit = p.GetAttribute("physxConvexHullCollision:hullVertexLimit").Get()
                self.assertTrue(len(xyz) <= limit <= 64)
                self.assertLessEqual(
                    p.GetAttribute("physxConvexHullCollision:minThickness").Get(), 0.0001
                )
                tri = xyz[faces(p)]
                volume = np.linalg.det(tri - xyz.mean(0)).sum() / 6
                self.assertAlmostEqual(volume / ConvexHull(xyz).volume, 1, places=5)
                for other in (display.GetChild(p.GetName()), self.view.GetPrimAtPath(p.GetPath())):
                    self.assertEqual(UsdGeom.Imageable(other).ComputeVisibility(), "inherited")
                    self.assertEqual(UsdGeom.Imageable(other).ComputePurpose(), "default")
                    self.assertEqual(other.GetAttribute("subdivisionScheme").Get(), "none")
                    self.assertEqual(
                        cache.GetLocalToWorldTransform(p), cache.GetLocalToWorldTransform(other)
                    )
                    for key in ("points", "faceVertexCounts", "faceVertexIndices"):
                        self.assertEqual(p.GetAttribute(key).Get(), other.GetAttribute(key).Get())

    def test_insulation_and_working_surfaces(self):
        for body in (self.base, self.lid):
            for p in body.GetChildren():
                finish = material(p).GetName()
                self.assertIn(finish, DENSITY)
                if p.GetName().startswith(("Knob_", "Pad_")):
                    self.assertEqual(finish, "Silicone")
                if p.GetName().startswith(("Skirt_", "Flange_", "Rim_")):
                    self.assertIn(finish, {"Steel", "Polished", "Brass"})
                api = UsdPhysics.MaterialAPI(material(p, "physics"))
                expected = (0.95, 0.85) if finish == "Silicone" else (0.28, 0.22)
                self.assertAlmostEqual(api.GetStaticFrictionAttr().Get(), expected[0])
                self.assertAlmostEqual(api.GetDynamicFrictionAttr().Get(), expected[1])
                self.assertEqual(api.GetRestitutionAttr().Get(), 0)

    def test_mesh_integrated_mass_center_and_inertia(self):
        # Integrate signed tetrahedra from triangle vertices and the origin.
        for body, low, high in ((self.base, 0.65, 0.8), (self.lid, 0.095, 0.13)):
            api = UsdPhysics.MassAPI(body)
            triangles, densities = [], []
            for p in body.GetChildren():
                tri = vertices(p)[faces(p)] * 0.001
                triangles.append(tri)
                densities.extend([DENSITY[material(p).GetName()]] * len(tri))
            tri = np.vstack(triangles)
            weights = np.linalg.det(tri) * densities / 6
            mass = weights.sum()
            self.assertTrue(low <= mass <= high)
            self.assertAlmostEqual(api.GetMassAttr().Get(), mass, places=6)
            total = tri.sum(axis=1)
            com = weights @ total / (4 * mass)
            np.testing.assert_allclose(api.GetCenterOfMassAttr().Get(), com, atol=1e-8)
            second = tri.transpose(0, 2, 1) @ tri + total[:, :, None] * total[:, None, :]
            second = np.einsum("i,ijk->jk", weights, second) / 20 - mass * np.outer(com, com)
            q = api.GetPrincipalAxesAttr().Get()
            axes = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
            moments = np.asarray(api.GetDiagonalInertiaAttr().Get())
            self.assertTrue((moments > 0).all())
            np.testing.assert_allclose(
                axes @ np.diag(moments) @ axes.T,
                np.trace(second) * np.eye(3) - second,
                atol=1e-6 * moments.max(),
            )

    def test_open_mouth_skirt_and_continuous_seat(self):
        rim = [vertices(p) for p in self.base.GetChildren() if p.GetName().startswith("Rim_")]
        skirt = [vertices(p) for p in self.lid.GetChildren() if p.GetName().startswith("Skirt_")]
        flange = [vertices(p) for p in self.lid.GetChildren() if p.GetName().startswith("Flange_")]
        self.assertAlmostEqual(radius(np.vstack(rim)).min(), 43, places=5)
        self.assertAlmostEqual(radius(np.vstack(skirt)).max(), 40.7, places=5)
        self.assertAlmostEqual(np.vstack(skirt)[:, 2].min(), -10, places=5)
        self.assertAlmostEqual(np.vstack(flange)[:, 2].min(), 0)
        self.assertAlmostEqual(np.vstack(rim)[:, 2].max(), 147, places=4)
        angles = np.arange(256) * 2 * np.pi / 256

        def circle(r, z):
            return np.column_stack((r * np.cos(angles), r * np.sin(angles), np.full(256, z)))

        self.assertTrue(occupies(rim, circle(47.8, 147)).all())
        self.assertTrue(occupies(flange, circle(47.8, 0)).all())
        self.assertTrue(occupies(skirt, circle(40.2, -9.8)).all())
        self.assertFalse(occupies(rim, circle(40.7, 145)).any())
        self.assertTrue(occupies(rim, circle(40.2, 145) + [0, 12, 0]).any())
        # Every piece above the floor lies outside a clear cylindrical bore.
        for p in self.base.GetChildren():
            xyz = vertices(p)
            if xyz[:, 2].max() > 4:
                direction = xyz[:, :2].mean(0)
                self.assertGreater((xyz[:, :2] @ direction).min() / np.linalg.norm(direction), 42.9)

    def test_key_engagement_and_knob(self):
        rim = [vertices(p) for p in self.base.GetChildren() if p.GetName().startswith("Rim_")]
        key = vertices(self.lid.GetChild("Key"))
        self.assertGreater(key[:, 0].min(), 40)
        self.assertTrue(occupies([key], [45, 0, -2]).all())
        self.assertFalse(occupies(rim, key + [0, 0, 147]).any())
        self.assertTrue(occupies(rim, [-45, 0, 145]).all())
        self.assertTrue(occupies(rim, [0, 45, 145]).all())
        self.assertEqual(material(self.lid.GetChild("Pointer")).GetName(), "Brass")
        self.assertEqual(material(self.base.GetChild("Rim_00")).GetName(), "Brass")
        knob = np.vstack(
            [vertices(p) for p in self.lid.GetChildren() if p.GetName().startswith("Knob_")]
        )
        np.testing.assert_allclose(np.ptp(knob, axis=0), [25, 25, 21], atol=1e-5)
        waist = knob[(knob[:, 2] > 14) & (knob[:, 2] < 18)]
        self.assertLess(radius(waist).max(), 9)

    def test_steam_vents_and_spout_inlet_are_open(self):
        lid = [vertices(p) for p in self.lid.GetChildren()]
        angles = np.deg2rad([-11.25, 0, 11.25])
        axes = np.column_stack((np.cos(angles), np.sin(angles)))
        # Probe the three vent axes through the entire dome thickness, then
        # the sheet just outside each hole on the same sloping section.
        vent = [[*(31.5 * axis), z] for axis in axes for z in np.linspace(3, 8, 21)]
        self.assertFalse(occupies(lid, vent).any())
        self.assertTrue(occupies(lid, [[*(34 * axis), 4.5] for axis in axes]).all())
        base = [vertices(p) for p in self.base.GetChildren()]
        self.assertFalse(occupies(base, [[x, 0, 31.5] for x in np.linspace(-82, -66, 41)]).any())
        self.assertTrue(occupies(base, [-71, 0, 39]).all())


if __name__ == "__main__":
    unittest.main()
