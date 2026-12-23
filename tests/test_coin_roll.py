"""Offline checks for the coin skills and their shared PhysX layer, without Kit."""

import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

import revobench

ROOT = Path(revobench.__file__).parent
PLANS = ROOT / "policies/coin_physx"
SIDES = ("left", "right")


class CoinAssets(unittest.TestCase):
    def test_rolls_and_continuations(self):
        starts = {f"roll_{h}_{d}" for h in SIDES for d in SIDES}
        suffixes = {f"toss_after_{h}_{d}" for h in SIDES for d in SIDES}
        suffixes.update(f"return_{a}_{h}_{h}" for h in SIDES for a in ("roll", "toss"))
        chain = PLANS.parent / "coin_chain"
        for folder, names in ((PLANS, starts), (chain, suffixes)):
            self.assertEqual({p.stem for p in folder.glob("*.npz")}, names)
            for name in names:
                with self.subTest(name=name), np.load(folder / (name + ".npz")) as plan:
                    fields = {"actor_condition", "run_id", "commands"}
                    targets = plan["commands"]
                    if folder == PLANS:
                        fields.update(("start", "coin"))
                        self.assertEqual(plan["coin"].shape, (7,))
                        self.assertAlmostEqual(
                            np.linalg.norm(plan["coin"][3:]), 1, places=6
                        )
                        self.assertEqual(
                            plan["coin"][0] > 0, name.startswith("roll_right_")
                        )
                        self.assertEqual(plan["start"].shape, (2, 28))
                        targets = np.concatenate([plan["start"][None], targets])
                    self.assertEqual(set(plan.files), fields)
                    action = "toss" if "toss" in name else "roll"
                    group = "G1V0T1" if action == "toss" else "G1V1T1"
                    self.assertEqual(str(plan["actor_condition"]), group)
                    family = "physx" if folder == PLANS else "chain"
                    self.assertTrue(
                        str(plan["run_id"]).startswith(f"coin_{family}_{action}_")
                    )
                    self.assertEqual(targets.shape[1:], (2, 28))
                    self.assertGreater(len(plan["commands"]), 60)
                    for key in fields - {"actor_condition", "run_id"}:
                        self.assertEqual(plan[key].dtype, np.float32)
                        self.assertTrue(np.isfinite(plan[key]).all())
                    thumbs = targets[:, :, 7:12]
                    expected = np.broadcast_to(
                        [0.8, 0.35, 0.18, 0.31, 0.23], thumbs.shape
                    )
                    np.testing.assert_allclose(thumbs, expected)
                    if action == "toss":
                        self.assertTrue(
                            (np.ptp(targets[:, :, :7], axis=0).max(axis=1) > 0.1).all()
                        )

    def test_free_coin(self):
        stage = Usd.Stage.Open(str(ROOT / "models/coin_roll_physics.usdc"))
        coin = stage.GetPrimAtPath("/coin")
        self.assertTrue(stage.GetPrimAtPath("/revotron_bimanual/root_joint"))
        self.assertTrue(coin.HasAPI(UsdPhysics.RigidBodyAPI))
        self.assertFalse(UsdPhysics.RigidBodyAPI(coin).GetKinematicEnabledAttr().Get())
        self.assertFalse(coin.GetAttribute("physxRigidBody:disableGravity").Get())
        self.assertAlmostEqual(UsdPhysics.MassAPI(coin).GetMassAttr().Get(), 0.01)
        rim = coin.GetChild("rim")
        self.assertTrue(rim.HasAPI(UsdPhysics.CollisionAPI))
        extents = np.ptp(UsdGeom.Mesh(rim).GetPointsAttr().Get(), axis=0)
        np.testing.assert_allclose(extents, [0.032, 0.032, 0.0024], atol=1e-7)
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Joint):
                for rel in prim.GetRelationships():
                    self.assertFalse(
                        any(str(p).startswith("/coin") for p in rel.GetTargets())
                    )
