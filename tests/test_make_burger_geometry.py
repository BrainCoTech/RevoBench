"""Compare the shipped burger meshes in body coordinates, without starting Kit."""

import unittest
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

MODELS = Path(__file__).resolve().parents[1] / "src/revobench/models"


def points(prim):
    return np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)


def outline(parts, directions):
    """Intersect each radial ray with the union, retaining valleys between lobes."""
    radii = np.zeros(directions.shape[1])
    for part in parts:
        planes = ConvexHull(part[:, :2]).equations
        dot = planes[:, :2] @ directions
        # Expand by ten nanometres to include rays on shared sector boundaries.
        with np.errstate(divide="ignore"):
            distances = (1e-8 - planes[:, 2, None]) / dot
        near = np.where(dot < 0, distances, -np.inf).max(axis=0)
        far = np.where(dot > 0, distances, np.inf).min(axis=0)
        radii = np.maximum(radii, np.where(near <= far, far, 0))
    return radii


class BurgerGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.display = Usd.Stage.Open(str(MODELS / "make_burger.usdc"))
        cls.physics = Usd.Stage.Open(str(MODELS / "make_burger_physics.usdc"))

    def layers(self):
        models = self.display.GetPrimAtPath("/World/Objects").GetChildren()
        self.assertEqual(len(models), 6)
        for model in models:
            yield model, self.physics.GetPrimAtPath("/" + model.GetName())

    def test_convex_parts_follow_the_rendered_silhouette(self):
        for model, body in self.layers():
            with self.subTest(layer=model.GetName()):
                visual = np.vstack([points(p) for p in model.GetChildren()])
                vertices = set(map(tuple, visual))
                parts = []
                for p in body.GetChildren():
                    self.assertTrue(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get())
                    self.assertEqual(
                        UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get(), "convexHull"
                    )
                    self.assertAlmostEqual(
                        p.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                    )
                    self.assertEqual(p.GetAttribute("physxCollision:restOffset").Get(), 0)
                    self.assertFalse(UsdGeom.Xformable(p).GetOrderedXformOps())
                    part = points(p)
                    self.assertTrue(all(tuple(x) in vertices for x in part))
                    faces = np.asarray(p.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
                    mesh = trimesh.Trimesh(part, faces, process=False)
                    self.assertTrue(mesh.is_volume)
                    np.testing.assert_allclose(mesh.volume, ConvexHull(part).volume, rtol=1e-6)
                    parts.append(part)
                collision = np.vstack(parts)
                for bound in (np.min, np.max):
                    np.testing.assert_allclose(bound(collision, 0), bound(visual, 0), atol=1e-7)
                # Sample all meridians of the original skin, excluding the two cap centers.
                rings = points(model.GetChild("skin"))[:-2].reshape(-1, 112, 3)
                radii = np.linalg.norm(rings[:, :, :2], axis=-1)
                rays = (rings[0, :, :2] / radii[0, :, None]).T
                np.testing.assert_allclose(outline(parts, rays), radii.max(0), atol=0.0006)

    def test_crown_falls_away_at_the_rim(self):
        bun = self.physics.GetPrimAtPath("/top_bun")
        xyz = np.vstack([points(p) for p in bun.GetChildren()])
        r = np.linalg.norm(xyz[:, :2], axis=1)
        self.assertGreater(xyz[r < 0.002, 2].max(), 0.014)
        self.assertLess(xyz[r > 0.038, 2].max(), 0.001)

    def test_mass_properties_follow_the_closed_skin(self):
        for model, body in self.layers():
            with self.subTest(layer=model.GetName()):
                skin = model.GetChild("skin")
                faces = np.asarray(skin.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
                solid = trimesh.Trimesh(points(skin), faces, process=False)
                self.assertTrue(solid.is_volume)
                mass = UsdPhysics.MassAPI(body)
                solid.density = mass.GetMassAttr().Get() / solid.volume
                self.assertTrue(200 <= solid.density <= 1100)
                np.testing.assert_allclose(
                    mass.GetCenterOfMassAttr().Get(), solid.center_mass, atol=1e-8
                )
                axes = mass.GetPrincipalAxesAttr().Get()
                basis = Rotation.from_quat([*axes.GetImaginary(), axes.GetReal()]).as_matrix()
                inertia = basis @ np.diag(mass.GetDiagonalInertiaAttr().Get()) @ basis.T
                np.testing.assert_allclose(inertia, solid.moment_inertia, atol=1e-11)
