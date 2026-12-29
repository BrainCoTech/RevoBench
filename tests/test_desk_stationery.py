"""Check the two stationery scenes without starting Kit or a renderer."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

with patch.dict(sys.modules, {"revobench.physics": MagicMock()}):
    from revobench import desk_stationery

MODELS = Path(__file__).resolve().parents[1] / "src/revobench/models"


class DeskAssets(unittest.TestCase):
    def test_same_convex_parts_in_display_and_physics(self):
        for name in ("desk_pens", "desk_drawer"):
            display = Usd.Stage.Open(str(MODELS / (name + ".usdc")))
            physics = Usd.Stage.Open(str(MODELS / (name + "_physics.usdc")))
            meshes = {
                str(p.GetPath()).removeprefix("/World").removeprefix("/Objects"): p
                for p in display.Traverse()
                if p.IsA(UsdGeom.Mesh)
            }
            parts = {
                str(p.GetPath()): p
                for p in physics.Traverse()
                if p.HasAPI(UsdPhysics.CollisionAPI) and not str(p.GetPath()).startswith("/Table/")
            }
            self.assertTrue(parts)
            self.assertEqual(meshes.keys(), parts.keys())
            cache = UsdGeom.XformCache()
            for path, body in parts.items():
                with self.subTest(scene=name, path=path):
                    mesh = meshes[path]
                    self.assertEqual(
                        cache.GetLocalToWorldTransform(mesh), cache.GetLocalToWorldTransform(body)
                    )
                    self.assertEqual(body.GetAttribute("physics:approximation").Get(), "convexHull")
                    self.assertAlmostEqual(
                        body.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                    )
                    self.assertEqual(body.GetAttribute("physxCollision:restOffset").Get(), 0.0)
                    self.assertLessEqual(len(body.GetAttribute("points").Get()), 255)
                    for attr in ("points", "faceVertexIndices", "faceVertexCounts"):
                        self.assertEqual(
                            mesh.GetAttribute(attr).Get(), body.GetAttribute(attr).Get()
                        )

    def test_only_the_cabinet_and_table_are_fixed(self):
        for name in ("desk_pens", "desk_drawer"):
            stage = Usd.Stage.Open(str(MODELS / (name + "_physics.usdc")))
            for p in stage.Traverse():
                if not p.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue
                self.assertEqual(
                    p.GetAttribute("physics:kinematicEnabled").Get(),
                    p.GetName() in ("Table", "Cabinet"),
                )
                if p.GetName() in ("Table", "Cabinet"):
                    continue
                props = UsdPhysics.MassAPI(p)
                self.assertGreater(props.GetMassAttr().Get(), 0)
                self.assertTrue(np.isfinite(props.GetCenterOfMassAttr().Get()).all())
                moments = np.array(props.GetDiagonalInertiaAttr().Get())
                self.assertTrue((moments > 0).all())
                self.assertLess(2 * moments.max(), moments.sum())


class DeskSafety(unittest.TestCase):
    def setUp(self):
        self.sim = MagicMock()
        links = ("Link4_L", "Link4_R", *(str(i) for i in range(64)))
        self.sim.meta.link_names = links
        self.sim.hand.get_link_transforms.return_value = np.ones((1, 66, 7))
        self.sim.clock = 1
        with patch.object(desk_stationery, "reporting_links", return_value=set(links)):
            self.guard = desk_stationery.DeskContacts(self.sim)

    def test_missing_sample_fails(self):
        self.sim.clock = 2
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            self.guard.verify()

    def test_final_substep_counts_even_without_an_impulse(self):
        head = SimpleNamespace(
            actor0="0",
            actor1="marker",
            collider0=0,
            collider1=1,
            contact_data_offset=0,
            num_contact_data=1,
        )
        point = SimpleNamespace(separation=-0.0004, impulse=[0, 0, 0])
        self.sim.sim.get_contact_report.return_value = ([head], [point])
        with patch.object(desk_stationery, "contact_body", side_effect=lambda a, c: (a, False)):
            self.guard.sample()
            self.assertAlmostEqual(self.guard.verify()["rigid_max_mm"], 0.4)
            self.sim.sim.get_contact_report.assert_called_once()
            for other, depth in [("1", -0.0001), ("Table", -0.0001), ("cap", -0.00051)]:
                self.guard.depth.clear()
                head.actor1, point.separation = other, depth
                self.sim.clock += 1
                with self.assertRaises(RuntimeError):
                    self.guard.verify()
