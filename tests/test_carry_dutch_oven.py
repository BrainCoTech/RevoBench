"""Check that the enamel and metal finishes preserve the free pot's geometry."""

import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class DutchOven(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Usd.Stage.Open(str(ROOT / "scenes/carry_dutch_oven.usda"))
        cls.physics = Usd.Stage.Open(str(ROOT / "models/carry_dutch_oven_physics.usdc"))
        obj = cls.scene.GetPrimAtPath("/World/Objects/object_0_dutch_oven")
        (cls.mesh,) = (p for p in Usd.PrimRange(obj) if p.IsA(UsdGeom.Mesh))

    def test_same_scan_and_transform_as_the_free_body(self):
        pot = self.physics.GetPrimAtPath("/Pot")
        self.assertFalse(UsdPhysics.RigidBodyAPI(pot).GetKinematicEnabledAttr().Get())
        self.assertAlmostEqual(UsdPhysics.MassAPI(pot).GetMassAttr().Get(), 2.0)
        (body,) = (p for p in Usd.PrimRange(pot) if p.HasAPI(UsdPhysics.CollisionAPI))
        cache = UsdGeom.XformCache()
        np.testing.assert_array_equal(
            cache.GetLocalToWorldTransform(self.mesh), cache.GetLocalToWorldTransform(body)
        )
        for name in ("points", "faceVertexIndices", "faceVertexCounts"):
            np.testing.assert_array_equal(
                self.mesh.GetAttribute(name).Get(), body.GetAttribute(name).Get()
            )

    def test_enamel_has_no_baked_lighting_and_knob_has_its_own_finish(self):
        binding = UsdShade.MaterialBindingAPI(self.mesh)
        enamel = binding.ComputeBoundMaterial()[0].ComputeSurfaceSource()[0]
        self.assertFalse(enamel.GetInput("diffuseColor").HasConnectedSource())
        self.assertEqual(enamel.GetInput("metallic").Get(), 0)
        (subset,) = binding.GetMaterialBindSubsets()
        self.assertGreater(len(subset.GetIndicesAttr().Get()), 0)
        steel = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
        surface = steel.ComputeSurfaceSource()[0]
        self.assertGreater(surface.GetInput("metallic").Get(), 0.8)
        grain = surface.GetInput("roughness").GetConnectedSource()[0]
        self.assertTrue(Path(grain.GetInput("file").Get().resolvedPath).is_file())
