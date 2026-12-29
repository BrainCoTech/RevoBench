"""Check the mass frame of the fixed power switch guide."""

import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


class PowerUnit(unittest.TestCase):
    def test_aluminium_guide_frame(self):
        models = Path(__file__).resolve().parents[1] / "src/revobench/models"
        stage = Usd.Stage.Open(str(models / "install_dimm_power_on_physics.usdc"))
        base = stage.GetPrimAtPath("/PowerUnit/base")
        # The switch sits in a hollow frame made of four aluminium rails.
        # The opening and the separate chassis contribute no mass to this link.
        rails = [np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), float) for p in base.GetChildren()]
        self.assertEqual(len(rails), 4)
        sizes = np.array([np.ptp(r, axis=0) for r in rails])
        centres = np.array([(r.min(0) + r.max(0)) / 2 for r in rails])
        masses = 2700 * sizes.prod(axis=1)
        centre = np.average(centres, axis=0, weights=masses)
        # Parallel axis theorem for the four disjoint boxes in link coordinates.
        variance = sizes**2 / 12 + (centres - centre) ** 2
        moments = masses @ (variance.sum(axis=1, keepdims=True) - variance)
        api = UsdPhysics.MassAPI(base)
        self.assertAlmostEqual(api.GetMassAttr().Get(), masses.sum(), places=7)
        np.testing.assert_allclose(api.GetCenterOfMassAttr().Get(), centre, atol=1e-8)
        np.testing.assert_allclose(api.GetDiagonalInertiaAttr().Get(), moments, rtol=2e-6)
        self.assertEqual(api.GetPrincipalAxesAttr().Get().GetReal(), 1)
