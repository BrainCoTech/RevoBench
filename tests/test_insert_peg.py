"""The square gauge, its working clearance and the measured release condition."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

with patch.dict(sys.modules, {"revobench.physics": MagicMock()}):
    from revobench.insertion import InsertPeg


ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


def vertices_mm(prim):
    points = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
    matrix = np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation())
    return (points @ matrix[:3, :3] + matrix[3, :3]) * 1000


class InsertPegAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.physics = Usd.Stage.Open(str(ROOT / "models/insert_peg_physics.usdc"))
        cls.scene = Usd.Stage.Open(str(ROOT / "scenes/insert_peg.usda"))
        cls.peg = cls.physics.GetPrimAtPath("/peg")
        cls.jig = cls.physics.GetPrimAtPath("/hole")

    def test_free_bodies_and_matching_closed_hulls(self):
        objects = self.scene.GetPrimAtPath("/World/Objects")
        self.assertEqual(objects.GetChildrenNames(), ["peg", "hole"])
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in self.physics.Traverse()))
        world = UsdGeom.XformCache().GetLocalToWorldTransform
        for body, n, mass in ((self.peg, 2, 0.134615), (self.jig, 6, 4.267598)):
            visible = objects.GetChild(body.GetName())
            self.assertEqual(world(visible), world(body))
            rb = UsdPhysics.RigidBodyAPI(body)
            self.assertTrue(rb.GetRigidBodyEnabledAttr().Get())
            self.assertFalse(rb.GetKinematicEnabledAttr().Get())
            self.assertEqual(body.GetAttribute("physxRigidBody:disableGravity").Get(), False)
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            api = UsdPhysics.MassAPI(body)
            self.assertAlmostEqual(api.GetMassAttr().Get(), mass, places=5)
            self.assertGreater(min(api.GetDiagonalInertiaAttr().Get()), 0)
            parts = [p for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI)]
            self.assertEqual(len(parts), n)
            meshes = [p for p in Usd.PrimRange(visible) if p.IsA(UsdGeom.Gprim)]
            self.assertEqual([p.GetName() for p in parts], [p.GetName() for p in meshes])
            for part, model in zip(parts, meshes, strict=True):
                self.assertEqual(world(part), world(model))
                self.assertEqual(UsdGeom.Imageable(model).ComputeVisibility(), "inherited")
                self.assertEqual(UsdGeom.Mesh(model).GetSubdivisionSchemeAttr().Get(), "none")
                for key in ("points", "faceVertexCounts", "faceVertexIndices"):
                    self.assertEqual(part.GetAttribute(key).Get(), model.GetAttribute(key).Get())
                faces = np.array(part.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
                solid = trimesh.Trimesh(vertices_mm(part), faces, process=False)
                self.assertTrue(solid.is_volume)
                self.assertAlmostEqual(solid.volume, solid.convex_hull.volume, delta=0.01)
                self.assertEqual(
                    UsdPhysics.MeshCollisionAPI(part).GetApproximationAttr().Get(), "convexHull"
                )
                self.assertTrue(UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get())
                self.assertAlmostEqual(
                    part.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(part.GetAttribute("physxCollision:restOffset").Get(), 0)
                mat, _ = UsdShade.MaterialBindingAPI(part).ComputeBoundMaterial("physics")
                surface = UsdPhysics.MaterialAPI(mat.GetPrim())
                friction = {"grip": (0.8, 0.7), "shaft": (0.25, 0.2)}.get(
                    part.GetName(), (0.3, 0.25)
                )
                self.assertAlmostEqual(surface.GetStaticFrictionAttr().Get(), friction[0])
                self.assertAlmostEqual(surface.GetDynamicFrictionAttr().Get(), friction[1])
                self.assertEqual(surface.GetRestitutionAttr().Get(), 0)

    def test_upright_pickup_and_elevated_horizontal_socket(self):
        world = UsdGeom.XformCache().GetLocalToWorldTransform
        peg, jig = (np.asarray(world(p)) for p in (self.peg, self.jig))
        np.testing.assert_allclose(peg[2, :3], [0, 0, -1], atol=1e-6)
        np.testing.assert_allclose(jig[0, :3], [0, 0, 1], atol=1e-6)
        self.assertAlmostEqual(peg[2, :3] @ jig[2, :3], 0, places=6)
        foot = vertices_mm(self.jig.GetChild("foot"))
        self.assertAlmostEqual(foot[:, 0].min(), -120, delta=2e-5)
        self.assertAlmostEqual(peg[3, 2] - 0.1, jig[3, 2] - 0.12)
        for part in ("foot", "pedestal"):
            self.assertLess(vertices_mm(self.jig.GetChild(part))[:, 0].max(), -23)

    def test_three_mm_clearance_on_all_four_sides(self):
        bar = np.vstack([vertices_mm(p) for p in self.peg.GetChildren()])
        np.testing.assert_allclose(np.ptp(bar, axis=0), [40, 40, 200], atol=2e-5)
        for i in range(4):
            wall = self.jig.GetChild(f"wall{i}")
            normal = np.array([(0, 1), (-1, 0), (0, -1), (1, 0)][i])
            v = vertices_mm(wall)
            extent = v[:, :2] @ normal
            self.assertAlmostEqual(extent.min(), 23, places=5)
            self.assertAlmostEqual(extent.min() - (bar[:, :2] @ normal).max(), 3, places=5)
            # Both corners of each wall run straight to the 0.9 mm rim break.
            flat = v[np.isclose(extent, 23)]
            for z in (-37.1, 37.1):
                edge = flat[np.isclose(flat[:, 2], z), :2] @ normal[::-1]
                np.testing.assert_allclose([edge.min(), edge.max()], [-23, 23], atol=1e-5)
            for z in (-38, 38):
                self.assertAlmostEqual(extent[np.isclose(v[:, 2], z)].min(), 23.9, places=5)


class InsertPegFit(unittest.TestCase):
    def setUp(self):
        self.base = Rotation.from_euler("ZY", [28, -90], degrees=True)
        self.hole = np.r_[[-0.04, 0.51, 0.9425], self.base.as_quat()]

    def pose(self, center, axis="y", angle=0):
        rotation = self.base * Rotation.from_euler(axis, angle, degrees=True)
        return np.r_[self.hole[:3] + self.base.apply(center), rotation.as_quat()]

    def test_released_in_moving_fixture_frame(self):
        # The exposed end sags under gravity until the mouth and roof bear.
        peg = self.pose([-0.005204, 0, 0.06425], "y", -4.789)
        self.assertTrue(InsertPeg.seated(peg, self.hole, 0, 0, 1.83, 0.51))
        for loads in ((1, 0, 1.83, 0.51), (0, 1, 1.83, 0.51), (0, 0, 1.32, 0), (0, 0, 0, 1)):
            self.assertFalse(InsertPeg.seated(peg, self.hole, *loads))

    def test_vertical_drop_rejected(self):
        hole = np.array([-0.04, 0.51, 0.8605, 0, 0, 0, 1])
        peg = hole.copy()
        peg[2] += 0.064
        self.assertFalse(InsertPeg.fits(peg, hole))
        self.assertFalse(InsertPeg.seated(peg, hole, 0, 1.32, 0, 0))

    def test_alignment_before_entry(self):
        aligned = self.pose([0, 0, 0.144])
        self.assertTrue(InsertPeg.fits(aligned, self.hole, entry=True))
        self.assertFalse(InsertPeg.fits(aligned, self.hole))
        for peg in (
            self.pose([0, 0, 0.136]),
            self.pose([0, 0, 0.144], "z", 12),
            self.pose([0, 0, 0.144], "y", 1.5),
            self.pose([0, 0.0031, 0.144]),
        ):
            self.assertFalse(InsertPeg.fits(peg, self.hole, entry=True))

    def test_missed_mark_and_wall_intersections(self):
        self.assertTrue(InsertPeg.fits(self.pose([0.0029, -0.0029, 0.064]), self.hole))
        self.assertFalse(InsertPeg.fits(self.pose([0.0031, 0, 0.064]), self.hole))
        for z in (0.068, 0.061):
            self.assertFalse(InsertPeg.fits(self.pose([0, 0, z]), self.hole))
        for axis, angle in (("z", 12), ("x", 180), ("y", 6)):
            peg = self.pose([0, 0, 0.064], axis, angle)
            self.assertFalse(InsertPeg.fits(peg, self.hole))

    def test_tip_inside_but_clipped_at_mouth(self):
        # Pivot around the tip centre. The tip still fits at +2 mm,
        # but 1.5 degrees of lean pushes the shaft through the upper wall.
        turn = Rotation.from_euler("y", 1.5, degrees=True)
        peg = self.pose([0.002, 0, -0.036] + turn.apply([0, 0, 0.1]), "y", 1.5)
        self.assertFalse(InsertPeg.fits(peg, self.hole))
