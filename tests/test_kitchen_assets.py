"""Independent checks of the kitchen scene and its private PhysX layer."""

import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
FOODS = {
    "meat_chunk_0": ("beef", 22),
    "meat_chunk_1": ("pork", 16),
    "potato_chunk_0": ("potato", 24),
    "carrot_slice": ("carrot", 13),
    "mushroom_slice": ("shiitake", 11),
}
FINISHES = {
    "cooking_pot": {"seasoned", "steel", "brass", "walnut"},
    "spatula": {"steel", "brass", "walnut"},
    "empty_bowl": {"porcelain"},
    **{body: {finish} for body, (finish, _) in FOODS.items()},
}
FRICTION = {
    "seasoned": (0.28, 0.22),
    "steel": (0.25, 0.20),
    "walnut": (0.95, 0.85),
    "brass": (0.32, 0.24),
    "porcelain": (0.56, 0.43),
    **{name: (0.50, 0.40) for name, _ in FOODS.values()},
}


def points(prim):
    m = np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation())
    return np.asarray(prim.GetAttribute("points").Get()) @ m[:3, :3] + m[3, :3]


def triangles(prim):
    return points(prim)[np.asarray(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)]


def material(prim, purpose=""):
    return UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(purpose)[0].GetPrim()


class KitchenAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Usd.Stage.Open(str(ROOT / "scenes/kitchen.usda"))
        cls.physics = Usd.Stage.Open(str(ROOT / "models/kitchen_physics.usdc"))
        cls.objects = cls.stage.GetPrimAtPath("/World/Objects")

    def test_free_bodies(self):
        for stage in (self.stage, self.physics):
            self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1.0)
            self.assertEqual(UsdGeom.GetStageUpAxis(stage), "Z")
            self.assertFalse(stage.GetCompositionErrors())
        self.assertEqual(set(self.objects.GetChildrenNames()), set(FINISHES))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in self.physics.Traverse()))
        bodies = {
            str(p.GetPath()) for p in self.physics.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        self.assertEqual(bodies, {"/Table"} | {"/" + name for name in FINISHES})
        for name in FINISHES:
            with self.subTest(name=name):
                p = self.physics.GetPrimAtPath("/" + name)
                rb = UsdPhysics.RigidBodyAPI(p)
                self.assertTrue(rb.GetRigidBodyEnabledAttr().Get())
                self.assertFalse(rb.GetKinematicEnabledAttr().Get())
                self.assertEqual(p.GetAttribute("physxRigidBody:disableGravity").Get(), False)
                self.assertEqual(p.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
                self.assertEqual(p.GetAttribute("physxContactReport:threshold").Get(), 0)
                np.testing.assert_array_equal(
                    UsdGeom.Xformable(p).GetLocalTransformation(),
                    UsdGeom.Xformable(self.objects.GetChild(name)).GetLocalTransformation(),
                )

    def test_identical_triangles_and_materials(self):
        for name, finishes in FINISHES.items():
            with self.subTest(name=name):
                body = self.physics.GetPrimAtPath("/" + name)
                view = self.objects.GetChild(name)
                self.assertEqual(set(view.GetChildrenNames()), finishes)
                groups = {key: [] for key in finishes}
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
                    self.assertLessEqual(
                        len(points(p)),
                        p.GetAttribute("physxConvexHullCollision:hullVertexLimit").Get(),
                    )
                    self.assertLessEqual(
                        p.GetAttribute("physxConvexHullCollision:minThickness").Get(), 0.00025
                    )
                    mat = material(p, "physics")
                    key = mat.GetName()
                    self.assertIn(key, finishes)
                    if p.GetName().startswith(("blade_", "shank_")):
                        self.assertEqual(key, "steel")
                    if (
                        p.GetName().startswith(("palm_", "fore_", "heel_"))
                        and "ring" not in p.GetName()
                    ):
                        self.assertEqual(key, "walnut")
                    if name == "cooking_pot" and p.GetName().startswith(("floor_", "wall_")):
                        self.assertEqual(key, "seasoned")
                    api = UsdPhysics.MaterialAPI(mat)
                    np.testing.assert_allclose(
                        [
                            api.GetStaticFrictionAttr().Get(),
                            api.GetDynamicFrictionAttr().Get(),
                            api.GetRestitutionAttr().Get(),
                        ],
                        (*FRICTION[key], 0),
                    )
                    tri = triangles(p)
                    # Signed volume of the closed, oriented surface must fill its hull.
                    volume = np.linalg.det(tri - tri.mean((0, 1))).sum() / 6
                    self.assertGreater(volume, 0)
                    self.assertAlmostEqual(volume / ConvexHull(points(p)).volume, 1, places=4)
                    groups[key].append(tri)
                for key, parts in groups.items():
                    p = view.GetChild(key)
                    self.assertEqual(material(p).GetName(), key)
                    self.assertEqual(UsdGeom.Imageable(p).ComputeVisibility(), "inherited")
                    self.assertEqual(p.GetAttribute("subdivisionScheme").Get(), "none")
                    np.testing.assert_array_equal(triangles(p), np.vstack(parts))
                    uv = UsdGeom.PrimvarsAPI(p).GetPrimvar("st")
                    self.assertEqual(uv.GetInterpolation(), "faceVarying")
                    self.assertEqual(len(uv.Get()), len(triangles(p)) * 3)
                    self.assertTrue(np.isfinite(uv.Get()).all())

    def test_pbr_maps(self):
        for key in FRICTION:
            base = self.stage.GetPrimAtPath("/World/KitchenLooks/" + key)
            shader = UsdShade.Shader(base.GetChild("Surface"))
            self.assertEqual(shader.GetIdAttr().Get(), "UsdPreviewSurface")
            self.assertTrue(shader.GetInput("roughness").HasConnectedSource())
            slots = ["diffuseColor"]
            if key in {finish for finish, _ in FOODS.values()}:
                slots.append("normal")
            for slot in slots:
                node = shader.GetInput(slot).GetConnectedSource()[0]
                file = node.GetPrim().GetAttribute("inputs:file").Get()
                self.assertFalse(Path(file.path).is_absolute())
                self.assertTrue(file.resolvedPath)
                with Image.open(file.resolvedPath) as img:
                    self.assertGreaterEqual(min(img.size), 512)
                    self.assertGreater(np.asarray(img).std(axis=(0, 1)).max(), 1)

    def test_mass_center_inertia(self):
        # Integrate signed tetrahedra independently of the builder. SI units.
        densities = {
            "seasoned": 7800,
            "steel": 7850,
            "brass": 8400,
            "walnut": 760,
            "porcelain": 2350,
        }
        for name in FINISHES:
            with self.subTest(name=name):
                body = self.physics.GetPrimAtPath("/" + name)
                api = UsdPhysics.MassAPI(body)
                mass = api.GetMassAttr().Get()
                parts = [
                    (triangles(p), material(p, "physics").GetName()) for p in body.GetChildren()
                ]
                tri = np.vstack([t for t, _ in parts])
                volumes = np.linalg.det(tri) / 6
                if name in FOODS:
                    self.assertAlmostEqual(mass, FOODS[name][1] / 1000)
                    self.assertTrue(850 < mass / volumes.sum() < 1300)
                    weights = volumes * mass / volumes.sum()
                else:
                    weights = volumes * np.concatenate(
                        [np.full(len(t), densities[k]) for t, k in parts]
                    )
                    self.assertAlmostEqual(weights.sum() / mass, 1.0, places=5)
                total = tri.sum(axis=1)
                center = weights @ total / (4 * mass)
                np.testing.assert_allclose(api.GetCenterOfMassAttr().Get(), center, atol=1e-7)
                second = (tri.transpose(0, 2, 1) @ tri + total[:, :, None] * total[:, None, :]) / 20
                second = np.einsum("i,ijk->jk", weights, second) - mass * np.outer(center, center)
                expected = np.trace(second) * np.eye(3) - second
                q = api.GetPrincipalAxesAttr().Get()
                axes = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
                moments = np.asarray(api.GetDiagonalInertiaAttr().Get())
                self.assertTrue((moments > 0).all())
                np.testing.assert_allclose(
                    axes @ np.diag(moments) @ axes.T, expected, atol=1e-6 * moments.max()
                )

    def test_contiguous_open_shells(self):
        for name, rows, base_radius, floor in (
            ("cooking_pot", 11, 55, 2.3),
            ("empty_bowl", 9, 34, 9),
        ):
            body = self.physics.GetPrimAtPath("/" + name)

            def vertices(key, body=body):
                return set(map(tuple, points(body.GetChild(key))))

            for i in range(60):
                previous = vertices(f"floor_{i // 15}")
                for j in range(rows):
                    panel = vertices(f"wall_{j:02}_{i:02}")
                    adjacent = vertices(f"wall_{j:02}_{(i + 1) % 60:02}")
                    self.assertEqual(len(panel & adjacent), 4)
                    self.assertEqual(len(panel & previous), 4)
                    previous = panel
                self.assertEqual(len(previous & vertices(f"rim_{i:02}")), 4)
            # The flat part of each vessel ends before the rising wall.
            for i in range(4):
                p = points(body.GetChild(f"floor_{i}")) * 1000
                self.assertAlmostEqual(
                    np.linalg.norm(p[:, :2], axis=1).max(), base_radius, places=4
                )
                self.assertAlmostEqual(p[:, 2].max(), floor, places=4)
            xy = np.asarray(body.GetAttribute("physics:centerOfMass").Get())[:2] * 1000
            self.assertLess(np.linalg.norm(xy), base_radius)

    def test_socket_outside_cooking_surface(self):
        pot = self.physics.GetPrimAtPath("/cooking_pot")
        # A plane separating the entire socket from the inner profile also
        # excludes a chord cutting into the wok between two rim points.
        socket = points(pot.GetChild("socket_0")) * 1000
        angle = np.deg2rad(66.5)
        normal = np.array([np.sin(angle), 0, -np.cos(angle)])
        limit = np.array([55, 0, 84.3]) @ normal + 82 * np.cos(np.deg2rad(3.5))
        self.assertGreater((socket @ normal).min(), limit + 0.25)
        self.assertLess((socket @ normal).min(), limit + 2.3)

    def test_scoop_and_wall_slice(self):
        tool = self.physics.GetPrimAtPath("/spatula")
        for i in range(8):
            p = points(tool.GetChild(f"blade_0_{i}")) * 1000
            edge = p[p[:, 0] < 5.5]
            self.assertEqual(len(edge), 4)
            for y in np.unique(edge[:, 1]):
                self.assertAlmostEqual(np.ptp(edge[edge[:, 1] == y, 2]), 0.48, places=4)
        handle = points(tool.GetChild("palm_0")) * 1000
        self.assertTrue(18 <= np.ptp(handle[:, 1]) <= 20.001)
        piece = self.physics.GetPrimAtPath("/mushroom_slice")
        pot = self.physics.GetPrimAtPath("/cooking_pot")
        side = (
            np.array(piece.GetAttribute("xformOp:translate").Get())
            - pot.GetAttribute("xformOp:translate").Get()
        )
        self.assertTrue(70 < np.linalg.norm(side[:2]) * 1000 < 90)
        self.assertLess(np.ptp(np.vstack([points(p) for p in piece.GetChildren()])[:, 2]), 0.012)
        self.assertGreater(piece.GetAttribute("xformOp:orient").Get().GetImaginary()[0], 0.1)


if __name__ == "__main__":
    unittest.main()
