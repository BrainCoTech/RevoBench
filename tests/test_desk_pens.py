"""Check independent desk bodies and reject pens missing their colour-coded well."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

with patch.dict(
    sys.modules,
    {name: MagicMock() for name in ("revobench.physics", "scipy.spatial.transform")},
):
    from revobench.desk_pens import DeskPens, in_well

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class Pens(unittest.TestCase):
    def test_same_free_objects_in_both_layers(self):
        physics = Usd.Stage.Open(str(ROOT / "models/desk_pens_physics.usdc"))
        display = Usd.Stage.Open(str(ROOT / "scenes/desk_pens.usda"))
        self.assertEqual(len(DeskPens.actions), len(DeskPens.targets))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in physics.Traverse()))
        for name in (*DeskPens.targets, "cap", "cup", "caddy"):
            body = physics.GetPrimAtPath("/" + name)
            visible = display.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
            self.assertEqual(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(visible).GetLocalTransformation(),
            )

    def test_well_checks_both_heel_and_shaft(self):
        base = np.array([0.0, 0.0, 0.01])
        up = np.array([0.0, 0.0, 1.0])
        self.assertTrue(in_well(base, up))
        self.assertFalse(in_well(base + [0.081, 0, 0], up))
        self.assertFalse(in_well(base + [0, 0, 0.025], up))
        self.assertFalse(in_well(base, -up))
        self.assertFalse(in_well(base, np.array([0.28, 0, 0.96])))
