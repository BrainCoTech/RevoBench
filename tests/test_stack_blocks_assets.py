"""Inspect the shipped teaching blocks without launching Kit."""

import unittest
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
BASE = "object_0_primitive_cube"
CAP = "object_1_primitive_cube"
CYLINDER = "object_2_primitive_cylinder"
DENSITIES = {BASE: 700, CAP: 710, CYLINDER: 665}


def solid(prim):
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    transform = np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    return trimesh.Trimesh(points @ transform[:3, :3] + transform[3, :3], indices, process=False)


class StackBlocksAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = Usd.Stage.Open(str(ROOT / "models/stack_blocks_physics.usdc"))
        cls.model = Usd.Stage.Open(str(ROOT / "models/stack_blocks.usdc"))
        cls.scene = Usd.Stage.Open(str(ROOT / "scenes/stack_blocks.usda"))
        cls.objects = cls.scene.GetPrimAtPath("/World/Objects")
        cls.world = UsdGeom.XformCache().GetLocalToWorldTransform

    def test_stage_and_free_bodies(self):
        for stage in (self.scene, self.model, self.sim):
            self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1)
            self.assertEqual(UsdGeom.GetStageUpAxis(stage), "Z")
        self.assertTrue(self.scene.GetPrimAtPath("/World/Detail").IsA(UsdGeom.Camera))
        self.assertEqual(self.objects.GetChildrenNames(), list(DENSITIES))
        self.assertFalse(any(p.HasAPI(UsdPhysics.CollisionAPI) for p in self.model.Traverse()))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in self.sim.Traverse()))
        bodies = {p.GetName() for p in self.sim.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        self.assertEqual(bodies, {"Table", *DENSITIES})
        for name in DENSITIES:
            body = self.sim.GetPrimAtPath("/" + name)
            api = UsdPhysics.RigidBodyAPI(body)
            self.assertTrue(api.GetRigidBodyEnabledAttr().Get())
            self.assertFalse(api.GetKinematicEnabledAttr().Get())
            self.assertEqual(body.GetAttribute("physxRigidBody:disableGravity").Get(), False)
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertTrue(np.allclose(api.GetVelocityAttr().Get(), 0))
            self.assertTrue(np.allclose(api.GetAngularVelocityAttr().Get(), 0))
            self.assertFalse(UsdGeom.Xformable(body).TransformMightBeTimeVarying())
            display = self.objects.GetChild(name)
            self.assertEqual(self.world(display), self.world(body))
            source = self.model.GetPrimAtPath(display.GetPath())
            self.assertEqual(self.world(display), self.world(source))
            self.assertEqual(display.GetChildrenNames(), ["geometry"])

    def test_shared_table_matches_studio(self):
        table = self.sim.GetPrimAtPath("/Table")
        self.assertTrue(UsdPhysics.RigidBodyAPI(table).GetKinematicEnabledAttr().Get())
        parts = [p for p in table.GetChildren() if p.HasAPI(UsdPhysics.CollisionAPI)]
        self.assertEqual(len(parts), 6)
        for part in parts:
            name = part.GetName()
            source = self.scene.GetPrimAtPath(f"/World/Table/Model/{name}/{name}")
            np.testing.assert_allclose(self.world(part), self.world(source), atol=1e-12)
            for key in ("points", "faceVertexIndices", "faceVertexCounts"):
                self.assertEqual(part.GetAttribute(key).Get(), source.GetAttribute(key).Get())
        mat = UsdPhysics.MaterialAPI.Get(self.sim, "/Table/Surface")
        self.assertEqual(mat.GetStaticFrictionAttr().Get(), 1)
        self.assertEqual(mat.GetDynamicFrictionAttr().Get(), 1)

    def test_no_hidden_geometry_or_extra_friction(self):
        colliders = [p for p in self.sim.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
        for geom in colliders:
            if geom.GetParent().GetName() == "Table":
                continue
            self.assertIn(geom.GetParent().GetName(), DENSITIES)
            self.assertTrue(geom.IsA(UsdGeom.Mesh))
            self.assertTrue(UsdPhysics.CollisionAPI(geom).GetCollisionEnabledAttr().Get())
            collision = UsdPhysics.MeshCollisionAPI(geom)
            self.assertEqual(collision.GetApproximationAttr().Get(), "convexHull")
            self.assertAlmostEqual(geom.GetAttribute("physxCollision:contactOffset").Get(), 0.00025)
            self.assertEqual(geom.GetAttribute("physxCollision:restOffset").Get(), 0)
            mat, _ = UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial("physics")
            surface = UsdPhysics.MaterialAPI(mat.GetPrim())
            self.assertAlmostEqual(surface.GetStaticFrictionAttr().Get(), 0.60)
            self.assertAlmostEqual(surface.GetDynamicFrictionAttr().Get(), 0.50)
            self.assertAlmostEqual(surface.GetRestitutionAttr().Get(), 0.05)

    def test_exact_convex_coverage(self):
        for name in DENSITIES:
            with self.subTest(name=name):
                display = self.objects.GetChild(name).GetChild("geometry")
                mesh = solid(display)
                self.assertTrue(mesh.is_volume)
                self.assertEqual(UsdGeom.Mesh(display).GetSubdivisionSchemeAttr().Get(), "none")
                colliders = self.sim.GetPrimAtPath("/" + name).GetChildren()
                self.assertEqual(len(colliders), 8 if name == CYLINDER else 1)
                vertices = []
                volume = 0
                for geom in colliders:
                    self.assertTrue(geom.HasAPI(UsdPhysics.CollisionAPI))
                    self.assertEqual(self.world(geom), self.world(display))
                    part = solid(geom)
                    self.assertTrue(part.is_volume)
                    self.assertLessEqual(len(part.vertices), 64)
                    hull = ConvexHull(part.vertices)
                    self.assertAlmostEqual(hull.volume, part.volume, delta=1e-12)
                    volume += hull.volume
                    vertices.append(set(map(tuple, part.vertices)))
                self.assertEqual(set.union(*vertices), set(map(tuple, mesh.vertices)))
                # USD points are float32. The two triangulations may pick
                # different diagonals of the same coplanar rim quads.
                np.testing.assert_allclose(volume, mesh.volume, rtol=np.finfo("f").eps)
                # Even the rim triangles must be on a hull. A matching bounding
                # box alone would admit a flat spot or a missing chamfer.
                for tri in mesh.triangles:
                    corners = set(map(tuple, tri))
                    self.assertTrue(any(corners <= v for v in vertices))

    def test_mass_and_full_inertia_from_tetrahedra(self):
        for name, density in DENSITIES.items():
            mesh = solid(self.objects.GetChild(name).GetChild("geometry"))
            api = UsdPhysics.MassAPI.Get(self.sim, "/" + name)
            self.assertEqual(api.GetDensityAttr().Get(), density)
            tri = mesh.triangles
            dm = density * np.linalg.det(tri) / 6
            self.assertAlmostEqual(api.GetMassAttr().Get(), dm.sum(), delta=5e-8)
            sums = tri.sum(axis=1)
            center = dm @ sums / (4 * dm.sum())
            np.testing.assert_allclose(api.GetCenterOfMassAttr().Get(), center, atol=1e-9)
            # Integrate xx^T over each origin-based tetrahedron.
            xx = tri.transpose(0, 2, 1) @ tri + sums[:, :, None] * sums[:, None, :]
            second = np.einsum("i,ijk->jk", dm / 20, xx)
            inertia = np.trace(second) * np.eye(3) - second
            self.assertEqual(api.GetPrincipalAxesAttr().Get().GetReal(), 1)
            np.testing.assert_allclose(
                np.diag(api.GetDiagonalInertiaAttr().Get()), inertia, atol=1e-11, rtol=1e-6
            )

    def test_chamfers_and_initial_support(self):
        for name in DENSITIES:
            body = self.objects.GetChild(name)
            mesh = solid(body.GetChild("geometry"))
            frame = np.asarray(self.world(body))
            world = mesh.vertices @ frame[:3, :3] + frame[3, :3]
            self.assertAlmostEqual(world[:, 2].min(), 0.8225, places=7)
            mm = 1000 * mesh.vertices
            if name != CYLINDER:
                half, cut = (28, 2.8) if name == BASE else (21.5, 2.3)
                self.assertEqual(len(mm), 24)
                expected = np.tile((half - cut, half - cut, half), (24, 1))
                np.testing.assert_allclose(np.sort(abs(mm), axis=1), expected, atol=1e-5)
                continue
            np.testing.assert_allclose(frame[2, :3], [-1, 0, 0], atol=1e-6)
            self.assertEqual(len(mm), 4 * 80 + 2)
            for z, r in [(31, 22.25), (28.75, 24.5)]:
                for sign in (-1, 1):
                    ring = mm[np.isclose(mm[:, 2], z * sign), :2]
                    ring = ring[np.linalg.norm(ring, axis=1) > 0]
                    self.assertEqual(len(ring), 80)
                    np.testing.assert_allclose(np.linalg.norm(ring, axis=1), r, atol=1e-5)
                    angles = np.sort(np.arctan2(ring[:, 1], ring[:, 0]))
                    np.testing.assert_allclose(np.diff(angles), 2 * np.pi / 80, atol=1e-6)

    def test_textures_and_end_markings(self):
        for name in DENSITIES:
            geom = self.objects.GetChild(name).GetChild("geometry")
            mat, _ = UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial()
            shader, _, _ = mat.ComputeSurfaceSource()
            self.assertEqual(shader.GetIdAttr().Get(), "UsdPreviewSurface")
            for key, space in [("diffuseColor", "sRGB"), ("roughness", "raw")]:
                texture, _, _ = shader.GetInput(key).GetConnectedSource()
                self.assertEqual(texture.GetInput("sourceColorSpace").Get(), space)
                path = texture.GetInput("file").Get()
                self.assertTrue(path.path.startswith("../textures/stack_blocks_"))
                with Image.open(path.resolvedPath) as image:
                    self.assertEqual(image.size, (3840, 1920))
                    if key == "diffuseColor":
                        color = np.asarray(image)
            uv = UsdGeom.PrimvarsAPI(geom).GetPrimvar("st")
            self.assertEqual(uv.GetInterpolation(), "faceVarying")
            coords = np.asarray(uv.Get()).reshape(-1, 3, 2)
            self.assertTrue(((coords > 0) & (coords < 1)).all())
            mesh = solid(geom)
            self.assertEqual(len(coords), len(mesh.faces))
            # The central stripe must remain visible on +Y after another
            # piece covers the top arrow. The opposite wall stays unpainted.
            height, width = color.shape[:2]
            for sign in (1, -1):
                front = mesh.face_normals[:, 1] * sign > 0.999
                u, v = coords[front].mean(axis=(0, 1))
                pixel = color[int((1 - v) * height), int(u * width)]
                stripe = pixel[1] > 185 if name == CYLINDER else pixel[0] < 80
                self.assertEqual(stripe, sign == 1)
            # Sample inside the top and bottom faces. Only +Z has a painted
            # arrow and ring, dark on light woods and ivory on walnut.
            for sign in (1, -1):
                face = coords[mesh.face_normals[:, 2] * sign > 0.99].reshape(-1, 2)
                lo, hi = (face.min(0), face.max(0))
                left, top = (np.array([lo[0], 1 - hi[1]]) * (width, height)).astype(int)
                right, bottom = (np.array([hi[0], 1 - lo[1]]) * (width, height)).astype(int)
                sample = color[top:bottom, left:right]
                ink = sample[:, :, 1] > 185 if name == CYLINDER else sample[:, :, 0] < 80
                if sign == 1:
                    self.assertGreater(ink.mean(), 0.12)
                    self.assertTrue(ink[ink.shape[0] // 2, ink.shape[1] // 2])
                    # The dot at the tail lies toward -Y, opposite the stripe.
                    coral = (sample[:, :, 0] > 180) & (sample[:, :, 1] < 95)
                    self.assertGreater(coral.mean(), 0.004)
                    self.assertGreater(np.nonzero(coral)[0].mean(), 0.65 * len(ink))
                else:
                    self.assertLess(ink.mean(), 0.001)
