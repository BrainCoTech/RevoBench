"""Offline mesh, inertia and fit checks for the cordless driver."""

import unittest
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
PARTS = {
    "/ScrewdriverStand": "screwdriver_stand/Model",
    "/ElectricScrewdriver/body": "electric_screwdriver/Model/body",
    "/ElectricScrewdriver/power_button": "electric_screwdriver/Model/power_button",
    "/ElectricScrewdriver/spindle": "electric_screwdriver/Model/spindle",
    "/ScrewWorkpiece/base": "workpiece/Model/base",
    "/ScrewWorkpiece/carriage": "workpiece/Model/carriage",
    "/ScrewWorkpiece/screw": "workpiece/Model/screw",
}
DENSITIES = {
    "rubber": 1090,
    "grip": 1090,
    "switch": 1170,
    "lamp": 1200,
    "graphite": 1180,
    "cap": 1180,
    "steel": 7850,
    "black_oxide": 7850,
    **dict.fromkeys(("satin", "petrol", "alloy", "knurl", "copper", "scale"), 2700),
}


def solid(p):
    """Collision solid in the link frame, in metres."""
    transform = np.asarray(UsdGeom.Xformable(p).GetLocalTransformation())
    points = np.asarray(p.GetAttribute("points").Get()) @ transform[:3, :3] + transform[3, :3]
    faces = np.asarray(p.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
    mesh = trimesh.Trimesh(points, faces, process=False)
    (material,) = p.GetRelationship("material:binding:physics").GetTargets()
    mesh.density = DENSITIES[material.name]
    return mesh


class DriverAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = Usd.Stage.Open(str(ROOT / "models/fasten_screw_physics.usdc"))
        cls.view = Usd.Stage.Open(str(ROOT / "scenes/fasten_screw.usda"))
        cls.bodies = {path: cls.sim.GetPrimAtPath(path) for path in PARTS}

    def test_free_assemblies_and_passive_rotation(self):
        bodies = {
            str(p.GetPath()) for p in self.sim.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        self.assertEqual(bodies, set(PARTS) | {"/Table"})
        self.assertFalse(any(p.IsA(UsdPhysics.FixedJoint) for p in self.sim.Traverse()))
        for p in self.bodies.values():
            self.assertTrue(p.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertIs(p.GetAttribute("physics:kinematicEnabled").Get(), False)
            self.assertIs(p.GetAttribute("physxRigidBody:disableGravity").Get(), False)
            self.assertEqual(p.GetAttribute("physxContactReport:threshold").Get(), 0)
        spin = self.sim.GetPrimAtPath("/ScrewWorkpiece/screw_spin")
        self.assertEqual(spin.GetAttribute("drive:angular:physics:stiffness").Get(), 0)
        self.assertEqual(spin.GetAttribute("drive:angular:physics:targetVelocity").Get(), 0)

    def test_visible_meshes_match_convex_contacts(self):
        cache = UsdGeom.XformCache()
        expected = set()
        root = self.view.GetPrimAtPath("/World/Objects")
        for path, body in self.bodies.items():
            model = self.view.GetPrimAtPath("/World/Objects/" + PARTS[path])
            for p in body.GetChildren():
                v = model.GetChild(p.GetName())
                expected.add(v)
                with self.subTest(part=p.GetPath()):
                    self.assertTrue(v.IsA(UsdGeom.Mesh))
                    self.assertEqual(UsdGeom.Imageable(v).ComputeVisibility(), "inherited")
                    self.assertEqual(v.GetAttribute("subdivisionScheme").Get(), "none")
                    self.assertEqual(
                        cache.GetLocalToWorldTransform(p), cache.GetLocalToWorldTransform(v)
                    )
                    for key in ("points", "faceVertexCounts", "faceVertexIndices"):
                        self.assertEqual(p.GetAttribute(key).Get(), v.GetAttribute(key).Get())
                    self.assertTrue(p.GetAttribute("physics:collisionEnabled").Get())
                    self.assertEqual(p.GetAttribute("physics:approximation").Get(), "convexHull")
                    self.assertEqual(p.GetAttribute("physxCollision:restOffset").Get(), 0)
                    self.assertAlmostEqual(
                        p.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                    )
                    mesh = solid(p)
                    self.assertLessEqual(len(mesh.vertices), 255)
                    self.assertTrue(mesh.is_volume)
                    self.assertAlmostEqual(
                        mesh.volume / ConvexHull(mesh.vertices).volume, 1, places=5
                    )
        self.assertEqual(expected, {p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Gprim)})

    def test_mass_and_tensor_from_density(self):
        for path, body in self.bodies.items():
            with self.subTest(link=path):
                solids = [solid(p) for p in body.GetChildren()]
                mass = sum(m.mass for m in solids)
                center = sum(m.center_mass * m.mass for m in solids) / mass
                tensor = sum(
                    m.moment_inertia_frame(trimesh.transformations.translation_matrix(center))
                    for m in solids
                )
                api = UsdPhysics.MassAPI(body)
                np.testing.assert_allclose(api.GetMassAttr().Get(), mass, rtol=1e-5)
                np.testing.assert_allclose(api.GetCenterOfMassAttr().Get(), center, atol=1e-7)
                axes = api.GetPrincipalAxesAttr().Get()
                rot = Rotation.from_quat([*axes.GetImaginary(), axes.GetReal()]).as_matrix()
                inertia = rot @ np.diag(api.GetDiagonalInertiaAttr().Get()) @ rot.T
                np.testing.assert_allclose(inertia, tensor, rtol=1e-5, atol=1e-10)

    def test_hex_clears_aligned_and_catches_on_rotation(self):
        bit = self.sim.GetPrimAtPath("/ElectricScrewdriver/spindle/hex_bit")
        socket = self.sim.GetPrimAtPath("/ScrewWorkpiece/screw/socket_00")
        vertices = solid(bit).vertices
        # The flank between the first two corners has its normal at 30 degrees.
        normal = np.array([np.sqrt(3) / 2, 0.5])
        wall = (solid(socket).vertices[:, :2] @ normal).min()
        self.assertGreater(wall, (vertices[:, :2] @ normal).max())
        self.assertLess(wall, np.linalg.norm(vertices[:, :2], axis=1).max())
        for p, expected in [
            (bit, (0.32, 0.26)),
            (socket, (0.32, 0.26)),
            (self.sim.GetPrimAtPath("/ElectricScrewdriver/body/grip"), (0.95, 0.85)),
        ]:
            (material,) = p.GetRelationship("material:binding:physics").GetTargets()
            mat = self.sim.GetPrimAtPath(material)
            values = [
                mat.GetAttribute(f"physics:{key}Friction").Get() for key in ("static", "dynamic")
            ]
            np.testing.assert_allclose(values, expected)
