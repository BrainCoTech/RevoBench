"""Geometry and passive-body checks for the divided pen stand."""

import hashlib
import unittest
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
SHARED_PEN = "b9e288b2287aff86765f250c890ff3383ac818b22ee68b4e1ccb792b3cfc3570"
SLOTS = {
    "pen": (-17.1, -17.1),
    "neighbor_pen_0": (17.1, -17.1),
    "neighbor_pen_1": (-17.1, 17.1),
    "neighbor_pen_2": (17.1, 17.1),
}
BODIES = {"holder", *SLOTS}


def mesh_mm(p):
    mesh = UsdGeom.Mesh(p)
    v = np.asarray(mesh.GetPointsAttr().Get(), float)
    m = np.asarray(UsdGeom.Xformable(p).GetLocalTransformation())
    f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    return trimesh.Trimesh((v @ m[:3, :3] + m[3, :3]) * 1000, f, process=False)


def material(p):
    surface = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0]
    return UsdPhysics.MaterialAPI(surface.GetPrim())


class InsertPenAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Usd.Stage.Open(str(ROOT / "scenes/insert_pen.usda"))
        cls.sim = Usd.Stage.Open(str(ROOT / "models/insert_pen_physics.usdc"))
        cls.solids = {
            name: {
                p.GetName(): mesh_mm(p) for p in cls.sim.GetPrimAtPath("/" + name).GetChildren()
            }
            for name in BODIES
        }

    def test_dedicated_model_and_shared_pen(self):
        used = {Path(layer.identifier).name for layer in self.scene.GetUsedLayers()}
        self.assertIn("insert_pen.usdc", used)
        self.assertNotIn("insert_pen_pen.usdc", used)
        self.assertNotIn("insert_pen_holder.usdc", used)
        shared = ROOT / "models/insert_pen_pen.usdc"
        self.assertEqual(hashlib.sha256(shared.read_bytes()).hexdigest(), SHARED_PEN)
        folder = (ROOT / "scenes/folder_store_pen.usda").read_text("utf-8")
        self.assertIn("@../models/insert_pen_pen.usdc@", folder)

    def test_free_bodies(self):
        for stage in (self.scene, self.sim):
            self.assertFalse(stage.GetCompositionErrors())
            self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1)
            self.assertEqual(UsdGeom.GetStageUpAxis(stage), "Z")
        objects = self.scene.GetPrimAtPath("/World/Objects")
        self.assertEqual(set(objects.GetChildrenNames()), BODIES)
        paths = {
            str(p.GetPath()) for p in self.sim.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        self.assertEqual(paths, {"/" + name for name in BODIES} | {"/Table"})
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in self.sim.Traverse()))
        for name in BODIES:
            p = self.sim.GetPrimAtPath("/" + name)
            self.assertIs(p.GetAttribute("physics:rigidBodyEnabled").Get(), True)
            self.assertIs(p.GetAttribute("physics:kinematicEnabled").Get(), False)
            self.assertIs(p.GetAttribute("physxRigidBody:disableGravity").Get(), False)
            self.assertEqual(p.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(p.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertEqual(objects.GetChild(name).GetChildrenNames(), ["Model"])

    def test_pen_print_and_marked_opening(self):
        for key in ("grip_sleeve", "barrel"):
            p = self.scene.GetPrimAtPath(f"/World/Objects/pen/Model/{key}")
            uv = UsdGeom.PrimvarsAPI(p).GetPrimvar("st").ComputeFlattened()
            self.assertEqual(len(uv), len(UsdGeom.Mesh(p).GetFaceVertexIndicesAttr().Get()))
            paint = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
            shader = paint.ComputeSurfaceSource()[0]
            texture = shader.GetInput("diffuseColor").GetConnectedSource()[0]
            file = texture.GetInput("file").Get()
            self.assertEqual(Path(file.resolvedPath), ROOT / "textures/insert_pen.png")
        holder = self.scene.GetPrimAtPath("/World/Objects/holder/Model")
        marks = {
            p.GetName()
            for p in holder.GetChildren()
            if UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPath().name
            == "turquoise"
        }
        self.assertEqual(
            marks, {"front_mark", "left_mark", "divider_mark", "divider_front_rim"}
        )

    def test_exact_visible_convex_meshes(self):
        cache = UsdGeom.XformCache()
        for name in BODIES:
            model = self.scene.GetPrimAtPath(f"/World/Objects/{name}/Model")
            body = self.sim.GetPrimAtPath("/" + name)
            self.assertEqual(set(model.GetChildrenNames()), set(body.GetChildrenNames()))
            for p in body.GetChildren():
                key = p.GetName()
                v = model.GetChild(key)
                with self.subTest(part=p.GetPath()):
                    self.assertTrue(v.IsA(UsdGeom.Mesh) and p.IsA(UsdGeom.Mesh))
                    self.assertTrue(p.HasAPI(UsdPhysics.CollisionAPI))
                    self.assertTrue(p.HasAPI(UsdPhysics.MeshCollisionAPI))
                    self.assertEqual(UsdGeom.Imageable(v).ComputeVisibility(), "inherited")
                    self.assertEqual(UsdGeom.Imageable(v).ComputePurpose(), "default")
                    self.assertTrue(UsdShade.MaterialBindingAPI(v).ComputeBoundMaterial()[0])
                    self.assertTrue(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get())
                    self.assertEqual(
                        p.GetAttribute("physics:approximation").Get(), "convexHull"
                    )
                    self.assertAlmostEqual(
                        p.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                    )
                    self.assertEqual(p.GetAttribute("physxCollision:restOffset").Get(), 0)
                    self.assertEqual(
                        p.GetAttribute("physxConvexHullCollision:minThickness").Get(), 0
                    )
                    self.assertEqual(p.GetAttribute("subdivisionScheme").Get(), "none")
                    for attr in (
                        "points",
                        "faceVertexCounts",
                        "faceVertexIndices",
                        "subdivisionScheme",
                    ):
                        self.assertEqual(v.GetAttribute(attr).Get(), p.GetAttribute(attr).Get())
                    self.assertEqual(
                        cache.GetLocalToWorldTransform(v),
                        cache.GetLocalToWorldTransform(p),
                    )
                    solid = self.solids[name][key]
                    self.assertTrue(solid.is_volume and solid.is_convex)
                    limit = p.GetAttribute("physxConvexHullCollision:hullVertexLimit").Get()
                    self.assertLess(len(solid.vertices), limit)
                    self.assertLessEqual(limit, 64)
                    mat = material(p)
                    self.assertEqual(mat.GetRestitutionAttr().Get(), 0)
                    if name == "pen":
                        sleeve = key.startswith(("grip_", "rib_", "groove_"))
                        np.testing.assert_allclose(
                            (
                                mat.GetStaticFrictionAttr().Get(),
                                mat.GetDynamicFrictionAttr().Get(),
                            ),
                            (0.90, 0.80) if sleeve else (0.35, 0.28),
                        )

    def test_mass_and_inertia_from_triangles(self):
        for name in BODIES:
            body = self.sim.GetPrimAtPath("/" + name)
            api = UsdPhysics.MassAPI(body)
            mass = api.GetMassAttr().Get()
            center = np.array(api.GetCenterOfMassAttr().Get(), float)
            if name == "pen":
                self.assertTrue(0.020 <= mass <= 0.026)
            elif name == "holder":
                self.assertTrue(0.280 <= mass <= 0.350)
                self.assertLess(center[2], 0.030)
            else:
                self.assertTrue(0.004 < mass < 0.020)
            # Integrate relative to the authored centre. The first moment
            # must vanish, and the second must reproduce the full tensor.
            props = []
            for p in body.GetChildren():
                rho = material(p).GetDensityAttr().Get()
                self.assertGreater(rho, 0)
                triangles = self.solids[name][p.GetName()].triangles * 0.001 - center
                props.append(trimesh.triangles.mass_properties(triangles, density=rho))
            self.assertAlmostEqual(sum(p.mass for p in props), mass, places=6)
            first = sum(p.mass * p.center_mass for p in props)
            np.testing.assert_allclose(first / mass, 0, atol=2e-8)
            tensor = sum(
                p.inertia
                + p.mass
                * (
                    np.eye(3) * (p.center_mass @ p.center_mass)
                    - np.outer(p.center_mass, p.center_mass)
                )
                for p in props
            )
            q = api.GetPrincipalAxesAttr().Get()
            axes = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
            moments = np.array(api.GetDiagonalInertiaAttr().Get())
            self.assertTrue(np.all(moments > 0))
            np.testing.assert_allclose(
                axes @ np.diag(moments) @ axes.T, tensor, atol=1e-10, rtol=1e-5
            )

    def test_horizontal_reset_and_cap_first_clearance(self):
        desk = self.sim.GetPrimAtPath("/Table")
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
        top = cache.ComputeWorldBound(desk).ComputeAlignedRange().GetMax()[2]
        for name in ("pen", "holder"):
            p = self.sim.GetPrimAtPath("/" + name)
            low = cache.ComputeWorldBound(p).ComputeAlignedRange().GetMin()[2]
            self.assertAlmostEqual(low - top, 0.00010, places=7)
            self.assertEqual(p.GetAttribute("xformOp:orient").Get().GetReal(), 1)
        pen = self.solids["pen"]
        vertices = np.vstack([s.vertices for s in pen.values()])
        np.testing.assert_allclose(
            [vertices[:, 0].min(), vertices[:, 0].max()], [-73, 73], atol=1e-5
        )
        self.assertAlmostEqual(pen["cap"].bounds[0, 2], pen["grip_sleeve"].bounds[0, 2])
        lateral = pen["grip_sleeve"].vertices[:, 1:] - [-0.2, 8]
        np.testing.assert_allclose(np.linalg.norm(lateral, axis=1), 7.4, atol=2e-6)
        self.assertLess(pen["crown"].bounds[1, 0], pen["cap"].bounds[0, 0])
        self.assertGreater(pen["ball"].bounds[0, 0], pen["nose"].bounds[1, 0])
        # Rotate the cap down around the shaft. The clip limits clearance
        # along X. Every section fits through the same 32 mm clear aperture.
        upright = Rotation.from_euler("y", -90, degrees=True).apply(vertices - [-73, -0.2, 8])
        gap = 16 - np.abs(upright[:, :2]).max(axis=0)
        np.testing.assert_allclose(gap, [6.45, 8.64653], atol=1e-4)

    def test_four_straight_wells_and_three_leaning_neighbors(self):
        parts = self.solids["holder"]
        np.testing.assert_allclose(parts["base"].extents[:2], [75, 75], atol=1e-5)
        self.assertAlmostEqual(parts["base"].bounds[1, 2], 8, places=5)
        np.testing.assert_allclose(parts["divider"].bounds[:, 1], [-1.1, 1.1], atol=1e-6)
        for name in ("divider_front", "divider_back"):
            np.testing.assert_allclose(parts[name].bounds[:, 0], [-1.1, 1.1], atol=1e-6)
        for name, axis, sign in (
            ("front", 1, -1),
            ("back", 1, 1),
            ("left", 0, -1),
            ("right", 0, 1),
        ):
            np.testing.assert_allclose(
                np.sort(parts[name].bounds[:, axis] * sign), [33.1, 35.3], atol=1e-5
            )
        for piece in parts.values():
            if piece.bounds[1, 2] <= 8.00001:
                continue
            for center in SLOTS.values():
                # Each wall, including the coloured lip, stays outside
                # the full clear square at every height above the floor.
                lo, hi = piece.bounds[:, :2] - center
                self.assertTrue(np.any((lo >= 15.99999) | (hi <= -15.99999)))
        np.testing.assert_allclose(parts["front_mark"].bounds[:, 2], [82, 86], atol=1e-5)
        cache = UsdGeom.XformCache()
        stand = cache.GetLocalToWorldTransform(self.sim.GetPrimAtPath("/holder"))
        for name, center in SLOTS.items():
            if name == "pen":
                continue
            obj = self.sim.GetPrimAtPath("/" + name)
            m = np.asarray(cache.GetLocalToWorldTransform(obj) * stand.GetInverse())
            tilt = np.degrees(np.arccos(m[2, 2]))
            self.assertTrue(9 < tilt < 13)
            pts = np.vstack([s.vertices for s in self.solids[name].values()])
            xyz = pts @ m[:3, :3] + m[3, :3] * 1000
            self.assertAlmostEqual(xyz[:, 2].min(), 8.05, places=4)
            self.assertGreater(xyz[:, 2].max(), 140)
            # Points below the rim and the section at the rim must all
            # stay within this pen's assigned well, leaving the target free.
            shaft = self.solids[name]["barrel" if name == "neighbor_pen_2" else "hexagon"]
            shaft_xyz = shaft.vertices @ m[:3, :3] + m[3, :3] * 1000
            hits = trimesh.intersections.mesh_plane(
                trimesh.Trimesh(shaft_xyz, shaft.faces, process=False),
                [0, 0, 1],
                [0, 0, 86],
            )
            inside = np.vstack([xyz[xyz[:, 2] <= 86], hits.reshape(-1, 3)])
            self.assertAlmostEqual(16 - np.abs(inside[:, :2] - center).max(), 0.04, places=4)


if __name__ == "__main__":
    unittest.main()
