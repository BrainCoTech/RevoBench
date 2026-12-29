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


class CoinChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        spec = importlib.util.spec_from_file_location(
            "revobench.coin_roll", ROOT / "coin_roll.py"
        )
        cls.module = importlib.util.module_from_spec(spec)
        physics = SimpleNamespace(
            Physics=object, BODY="", STEP=1 / 480, joint_names=None, show_pose=None
        )
        with patch.dict(sys.modules, {"revobench.physics": physics}):
            spec.loader.exec_module(cls.module)

    def setUp(self):
        self.skill = s = self.module.CoinRoll.__new__(self.module.CoinRoll)
        s.initial = np.array([0.0, 0.0, 1.10, 0.0, 0.0, 0.0, 1.0])
        s.pose = s.initial.copy()
        s.route = (0, 1, 2, 3)
        s.source = 0
        s.direction = "left"
        s.fingers = np.arange(8).reshape(2, 4, 1)
        s.non_fingers = np.zeros(8, bool)
        s.toss = s.caught = s.launched = s.edge = False
        s.hold = s.gap = s.reached = s.flips = s.flight = 0
        s.previous_nz = 1.0

    def test_nail_and_silicone_on_one_link_have_different_budgets(self):
        from unittest.mock import Mock

        s = self.skill
        s.pads = {17}
        h = Mock(collider0=10, collider1=11, contact_data_offset=1, num_contact_data=1)
        sample = Mock(separation=-0.0005)
        s.sim = Mock()
        s.sim.get_contact_report.return_value = ([h], [Mock(separation=-1), sample])
        s._check_contacts(1)
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            s._check_contacts(2)
        for depth in (0.51, 0.75, 1.382, 1.999, 2.0):
            with self.subTest(depth=depth):
                h.collider0 = 10
                sample.separation = -depth / 1000
                with self.assertRaisesRegex(RuntimeError, "shell"):
                    s._check_contacts(1)
                h.collider0 = 17
                if depth < 2:
                    s._check_contacts(1)
                else:
                    with self.assertRaisesRegex(RuntimeError, "pad"):
                        s._check_contacts(1)
        with self.assertRaisesRegex(RuntimeError, "shell"):
            self.module.check_depth(float("nan"), False)

    def test_sliding_across_all_fingers_is_not_a_roll(self):
        s = self.skill
        for i in s.route:
            loads = np.eye(8)[i] * 0.1
            s.pose[0] = 0.025 * i
            for _ in range(125):
                s._roll(loads)
        self.assertEqual(s.flips, 0)
        with self.assertRaisesRegex(RuntimeError, "Incomplete coin roll"):
            s._verify_end()

    def test_face_changes_must_pass_through_an_edge(self):
        s = self.skill
        for i in s.route:
            s.pose[0] = 0.025 * i
            s.pose[3:] = (1, 0, 0, 0) if i % 2 else (0, 0, 0, 1)
            for _ in range(125):
                s._roll(np.eye(8)[i] * 0.1)
        self.assertEqual(s.flips, 3)
        self.assertEqual(s.reached, 1)
        with self.assertRaisesRegex(RuntimeError, "Incomplete coin roll"):
            s._verify_end()

    def test_roll_must_finish_flat_on_the_expected_face(self):
        s = self.skill
        s.reached, s.flips, s.hold = 4, 3, 120
        s.pose[0] = 0.075
        for nz in (-0.90675, -0.979, -0.98, 1.0):
            s.pose[3:] = (np.sqrt((1 - nz) / 2), 0, 0, np.sqrt((1 + nz) / 2))
            with (
                self.subTest(nz=nz),
                self.assertRaisesRegex(RuntimeError, "Incomplete"),
            ):
                s._verify_end()
        s.pose[3:] = (1, 0, 0, 0)
        s._verify_end()
        s.route = (3, 2, 1, 0)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            s._verify_end()
        s.pose[3:] = (0, 0, 0, 1)
        s._verify_end()

    def test_roll_travel_limit_is_per_frame_not_per_substep(self):
        from unittest.mock import Mock

        s = self.skill
        s.complete = False
        s.clock = s.tick = 0
        s.command = np.zeros((1, 1))
        s.ids = np.array([0])
        s.commands = np.zeros((3, 1))
        s.hand = s.sim = s.touch = Mock()
        s.touch.get_contact_force_matrix.return_value = np.zeros((1, 8, 3))
        s.touch.get_contact_data.return_value = [None] * 4 + [np.array([0])]
        s._check_contacts = s._roll = s.show = Mock()
        s.coin = Mock()
        for dx in (0.0069, 0.007, 0.00744):
            s.pose = s.initial.copy()
            poses = np.tile(s.initial, (9, 1))
            poses[:, 0] = np.linspace(0, dx, 9)
            s.coin.get_transforms.side_effect = poses[:, None, :]
            with self.subTest(dx=dx):
                if dx < 0.007:
                    self.assertFalse(s.step())
                else:
                    with self.assertRaisesRegex(RuntimeError, "one roll frame"):
                        s.step()

    def test_catch_requires_uninterrupted_flight_then_a_still_hold(self):
        from unittest.mock import Mock

        s = self.skill
        s.toss = True
        launch, catch = np.eye(8)[[3, 4]] * 0.1
        s._toss(launch, 1)
        for _ in range(95):
            s._toss(np.zeros(8), 0)
        with self.assertRaisesRegex(RuntimeError, "No free flight"):
            s._toss(catch, 1)
        for _ in range(96):
            s._toss(np.zeros(8), 0)
        for _ in range(119):
            s._toss(catch, 1)
        with self.assertRaisesRegex(RuntimeError, "settle"):
            s._verify_end()
        s._toss(catch, 1)
        s.coin = Mock()
        vel = np.zeros((1, 6))
        s.coin.get_velocities.return_value = vel
        vel[0, 0] = 0.011
        with self.assertRaisesRegex(RuntimeError, "settle"):
            s._verify_end()
        vel[:] = 0
        s._verify_end()
