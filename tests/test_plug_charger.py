"""Inspect the shipped adapter, socket and measured-pose checks without Kit."""

import unittest
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from revobench.charger import SOCKET, Charger, blade_fit

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


def solid(prim):
    mesh = UsdGeom.Mesh(prim)
    points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
    local = np.array(mesh.GetLocalTransformation())
    triangles = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    return trimesh.Trimesh(points @ local[:3, :3] + local[3, :3], triangles, process=False)


def material(prim):
    binding, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    return binding.GetPrim()


class AdapterAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.physics = Usd.Stage.Open(str(ROOT / "models/plug_charger_physics.usdc"))
        cls.scene = Usd.Stage.Open(str(ROOT / "scenes/plug_charger.usda"))
        cls.plug = cls.physics.GetPrimAtPath("/charger")
        cls.panel = cls.physics.GetPrimAtPath("/receptacle")

    def test_identical_convex_parts(self):
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in self.physics.Traverse()))
        self.assertFalse(self.panel.HasAPI(UsdPhysics.RigidBodyAPI))
        self.assertEqual(self.panel.GetAttribute("xformOp:translate").Get(), Gf.Vec3d(*SOCKET))
        world = UsdGeom.XformCache().GetLocalToWorldTransform
        for body in (self.plug, self.panel):
            model = self.scene.GetPrimAtPath("/World/Objects/" + body.GetName())
            self.assertEqual(model.GetChildrenNames(), body.GetChildrenNames())
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            for part in body.GetChildren():
                with self.subTest(part=part.GetName()):
                    display = model.GetChild(part.GetName())
                    self.assertEqual(world(display), world(part))
                    self.assertFalse(display.HasAPI(UsdPhysics.CollisionAPI))
                    for key in ("points", "faceVertexIndices", "faceVertexCounts", "extent"):
                        self.assertEqual(
                            display.GetAttribute(key).Get(), part.GetAttribute(key).Get()
                        )
                    self.assertTrue(UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get())
                    mesh = UsdPhysics.MeshCollisionAPI(part)
                    self.assertEqual(mesh.GetApproximationAttr().Get(), "convexHull")
                    shape = solid(part)
                    self.assertTrue(shape.is_volume)
                    self.assertAlmostEqual(shape.volume, shape.convex_hull.volume, delta=1e-12)
                    self.assertAlmostEqual(
                        part.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                    )
                    self.assertEqual(part.GetAttribute("physxCollision:restOffset").Get(), 0)

    def test_free_body_mass_and_inertia(self):
        rigid = UsdPhysics.RigidBodyAPI(self.plug)
        self.assertTrue(rigid.GetRigidBodyEnabledAttr().Get())
        self.assertFalse(rigid.GetKinematicEnabledAttr().Get())
        self.assertFalse(self.plug.GetAttribute("physxRigidBody:disableGravity").Get())
        self.assertEqual(self.plug.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
        mass = UsdPhysics.MassAPI(self.plug)
        density = {"Nickel": 8500, "Alloy": 2700, "Rubber": 1120, "Graphite": 1060}
        parts = []
        for part in self.plug.GetChildren():
            shape = solid(part)
            shape.density = density.get(material(part).GetName(), 470)
            parts.append(shape)
        total = sum(s.mass for s in parts)
        self.assertTrue(0.065 <= total <= 0.085)
        self.assertAlmostEqual(total, mass.GetMassAttr().Get(), places=7)
        center = sum(s.mass * s.center_mass for s in parts) / total
        np.testing.assert_allclose(center, mass.GetCenterOfMassAttr().Get(), atol=1e-8)
        tensor = np.zeros((3, 3))
        for shape in parts:
            d = shape.center_mass - center
            tensor += shape.moment_inertia + shape.mass * (np.eye(3) * (d @ d) - np.outer(d, d))
        axes = np.asarray(Gf.Matrix3d(Gf.Quatd(mass.GetPrincipalAxesAttr().Get())))
        principal = np.asarray(mass.GetDiagonalInertiaAttr().Get())
        self.assertTrue((principal > 0).all())
        np.testing.assert_allclose(tensor, axes.T @ np.diag(principal) @ axes, atol=1e-10)

    def test_contact_materials(self):
        for name, expected in (
            ("housing", (0.85, 0.75)),
            ("rib_left_0", (0.85, 0.75)),
            ("blade_left", (0.25, 0.20)),
            ("blade_right", (0.25, 0.20)),
        ):
            mat = UsdPhysics.MaterialAPI(material(self.plug.GetChild(name)))
            self.assertAlmostEqual(mat.GetStaticFrictionAttr().Get(), expected[0])
            self.assertAlmostEqual(mat.GetDynamicFrictionAttr().Get(), expected[1])
            self.assertEqual(mat.GetRestitutionAttr().Get(), 0)

    def test_rectangular_slots_and_occupied_neighbor(self):
        pieces = {p.GetName(): solid(p).bounds * 1000 for p in self.panel.GetChildren()}
        for name in ("free_low", "free_high", "free_cheek_low", "free_cheek_high", "free_bridge"):
            shape = solid(self.panel.GetChild(name))
            self.assertAlmostEqual(shape.volume, np.prod(shape.extents), delta=1e-12)
            np.testing.assert_allclose(pieces[name][:, 0], [0, 21], atol=1e-5)
        for sign, name in ((-1, "left"), (1, "right")):
            blade = solid(self.plug.GetChild("blade_" + name)).bounds * 1000
            np.testing.assert_allclose(blade[1] - blade[0], [17, 1.55, 6.35], atol=1e-5)
            self.assertAlmostEqual(blade[:, 1].mean(), sign * 6.35, places=5)
            low, high = ("cheek_low", "bridge") if sign == -1 else ("bridge", "cheek_high")
            opening = np.array(
                [
                    [pieces["free_" + low][1, 1], pieces["free_low"][1, 2]],
                    [pieces["free_" + high][0, 1], pieces["free_high"][0, 2]],
                ]
            )
            np.testing.assert_allclose(abs(opening - blade[:, 1:]), [[0.55, 0.32]] * 2, atol=1e-5)
            for part, bounds in pieces.items():
                overlap = np.minimum(bounds[1], blade[1]) - np.maximum(bounds[0], blade[0])
                self.assertFalse((overlap > 1e-5).all(), part)
        self.assertIn("occupied", pieces)
        for i in range(2):
            np.testing.assert_allclose(pieces[f"occupied_blade_{i}"][:, 0], [-0.2, 17], atol=1e-5)


class Insertion(unittest.TestCase):
    def seated(self, offset_mm, rpy=(0, 0, 0), settled=None):
        task = Charger.__new__(Charger)
        position = SOCKET + np.array(offset_mm) * 0.001
        task.pose = lambda: (position, Rotation.from_euler("xyz", rpy, degrees=True))
        return task.inserted(settled)

    def test_both_blades_and_gravity_settled_pose(self):
        depth, excess = blade_fit(SOCKET, Rotation.identity())
        self.assertAlmostEqual(depth, 0.017)
        self.assertAlmostEqual(excess, -0.00032)
        self.assertTrue(self.seated((-0.45, 0, 0)))
        self.assertTrue(self.seated((-0.92, 0, -0.36), (0, -2.4, 0)))

    def test_shallow_skewed_and_drifting_plugs(self):
        for offset in ((-3, 0, 0), (1, 0, 0), (0, 0.8, 0), (0, 0, -0.6), (0, 92, 0)):
            self.assertFalse(self.seated(offset))
        for rotation in ((7, 0, 0), (0, 3, 0), (0, 0, 4), (0, 0, 180)):
            self.assertFalse(self.seated((-0.6, 0, 0), rotation))
        self.assertFalse(self.seated((-1.3, 0, 0), settled=SOCKET))


if __name__ == "__main__":
    unittest.main()
