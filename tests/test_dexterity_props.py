"""Display geometry and solver envelopes for the four dexterity props."""

import unittest
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics

import revobench

MODELS = Path(revobench.__file__).parent / "models"


def model(name):
    return Usd.Stage.Open(str(MODELS / f"{name}.usdc"))


def points(prim):
    return np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())


class DexterityProps(unittest.TestCase):
    def test_keyboard_switches_and_caps(self):
        view = model("typing_workstation")
        physics = model("type_text_physics")
        for i in range(61):
            with self.subTest(key=i):
                path = f"/Keyboard/key_{i:02d}"
                key = physics.GetPrimAtPath(path)
                cap = view.GetPrimAtPath(path)
                np.testing.assert_allclose(
                    cap.GetAttribute("xformOp:translate").Get(),
                    key.GetAttribute("xformOp:translate").Get(),
                    atol=1e-8,
                )
                shell = key.GetChild("cap")
                size = np.array(shell.GetAttribute("xformOp:scale").Get())
                mass = UsdPhysics.MassAPI(key).GetMassAttr().Get()
                self.assertGreater(mass / np.prod(size), 250)
                self.assertLess(mass / np.prod(size), 1350)
                verts = points(cap.GetChild("cap"))
                np.testing.assert_allclose(np.ptp(verts, axis=0), size, atol=1e-7)
                # The center of the shallow dish is below the surrounding crown.
                self.assertAlmostEqual(verts[:, 2].max(), 0.0)
                self.assertLess(verts[-1, 2], -0.0001)
                switch = physics.GetPrimAtPath(f"/Keyboard/switch_{i:02d}")
                for attr, expected in (
                    ("physics:lowerLimit", -0.004),
                    ("physics:upperLimit", 0.0),
                    ("drive:linear:physics:stiffness", 160.0),
                    ("drive:linear:physics:damping", 0.5),
                    ("drive:linear:physics:maxForce", 10.0),
                ):
                    self.assertAlmostEqual(switch.GetAttribute(attr).Get(), expected)

    def test_free_props_have_closed_textured_surfaces(self):
        for asset, path in (
            ("coin_roll", "/Token/Medallion"),
            ("beanbag_toss", "/Bag/Panels"),
            ("revo3_penspin_plain_pen_238mm", "/Object/VisualMesh"),
        ):
            with self.subTest(asset=asset):
                stage = model(asset)
                prim = stage.GetPrimAtPath(path)
                faces = np.asarray(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get())
                surface = trimesh.Trimesh(
                    points(prim), faces.reshape(-1, 3), process=False
                )
                self.assertTrue(surface.is_volume)
                self.assertGreater(surface.area_faces.min(), 0)
                self.assertFalse(prim.HasAPI(UsdPhysics.CollisionAPI))
                uv = np.asarray(prim.GetAttribute("primvars:st").Get())
                self.assertIn(len(uv), (len(surface.vertices), faces.size))
                self.assertTrue(np.isfinite(uv).all())
                files = [
                    p.GetAttribute("inputs:file").Get()
                    for p in stage.Traverse()
                    if p.HasAttribute("inputs:file")
                ]
                self.assertTrue(files)
                self.assertTrue(all(Path(f.resolvedPath).is_file() for f in files))

    def test_pen_offsets_and_inertia(self):
        stage = model("pen_spin_physics")
        pen = stage.GetPrimAtPath("/Object")
        body = UsdPhysics.MassAPI(pen)
        self.assertAlmostEqual(body.GetMassAttr().Get(), 0.013)
        np.testing.assert_allclose(
            body.GetDiagonalInertiaAttr().Get(), [1.63e-7, 6.1446e-5, 6.1446e-5]
        )
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                self.assertEqual(
                    prim.GetAttribute("physxCollision:restOffset").Get(), 0
                )
                self.assertAlmostEqual(
                    prim.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
        view = model("revo3_penspin_plain_pen_238mm")
        visual = points(view.GetPrimAtPath("/Object/VisualMesh"))
        hull = np.vstack([points(p) for p in pen.GetChild("Collisions").GetChildren()])
        np.testing.assert_allclose(
            np.ptp(visual, axis=0), np.ptp(hull, axis=0), atol=1e-7
        )
        self.assertLessEqual(np.linalg.norm(visual[:, 1:], axis=1).max(), 0.0050001)

    def test_coin_relief_stays_within_collision_blank(self):
        stage = model("coin_roll_physics")
        coin = stage.GetPrimAtPath("/coin")
        np.testing.assert_allclose(
            UsdPhysics.MassAPI(coin).GetDiagonalInertiaAttr().Get(),
            [6.448e-7, 6.448e-7, 1.28e-6],
        )
        hull = points(coin.GetChild("rim"))
        view = model("coin_roll")
        vertices = points(view.GetPrimAtPath("/Token/Medallion"))
        np.testing.assert_allclose(
            np.ptp(vertices, axis=0), np.ptp(hull, axis=0), atol=1e-7
        )
        # Every point of each reed and bevel must remain inside all 48 flats.
        angles = (np.arange(48) + 0.5) * np.pi / 24
        for normal in np.column_stack((np.cos(angles), np.sin(angles))):
            outer = np.max(hull[:, :2] @ normal)
            self.assertAlmostEqual((vertices[:, :2] @ normal).max(), outer, places=7)
