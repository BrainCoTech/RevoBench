"""Check the free lid and both dry pipetting stations without launching Kit."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from revobench.appliances import Pot

KIT = ("carb", "omni", "omni.physx", "omni.physics", "omni.physx.bindings._physx")
with patch.dict(sys.modules, {name: MagicMock() for name in KIT}):
    from revobench.pipette import Pipette

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class PotTests(unittest.TestCase):
    def test_pot_and_lid_have_six_free_axes(self):
        stage = Usd.Stage.Open(str(ROOT / "models/lift_pot_lid_physics.usdc"))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse()))
        for path in ("/pot/base", "/pot/link_0"):
            body = stage.GetPrimAtPath(path)
            rigid = UsdPhysics.RigidBodyAPI(body)
            self.assertTrue(rigid)
            self.assertTrue(rigid.GetRigidBodyEnabledAttr().Get())
            self.assertFalse(rigid.GetKinematicEnabledAttr().Get())
            for attr in ("lockedPosAxis", "lockedRotAxis", "disableGravity"):
                self.assertFalse(body.GetAttribute("physxRigidBody:" + attr).Get())
            self.assertGreater(UsdPhysics.MassAPI(body).GetMassAttr().Get(), 0)
            self.assertTrue(any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(body)))
        self.assertTrue(
            stage.GetPrimAtPath("/pot/link_0/GlassAndRim").HasAPI(UsdPhysics.CollisionAPI)
        )

    def setUp(self):
        # Supply the observed poses and forces. Pot.run chooses the destination,
        # checks the carrying grip and verifies support after each release.
        self.sim = sim = MagicMock()
        sim.target = sim.home = np.zeros((2, 28))
        sim.move.side_effect = lambda q, ticks, label: [label]
        self.task = task = Pot.__new__(Pot)
        task.open = sim.home.copy()
        task.step = 1 / 480
        task.base = MagicMock()
        task.base.get_transforms.return_value = np.array([[0, 0.6, 0.8225, 0, 0, 0, 1]])
        task.lid = MagicMock()
        task.lid.get_velocities.return_value = np.zeros((1, 6))
        task.regrasp = MagicMock(return_value=task.open)
        task.force = MagicMock(return_value=np.full(3, 2.0))
        task.hand, task.support = MagicMock(), MagicMock()
        self.hand = np.zeros((1, 1, 3))
        self.support = np.zeros((1, 2, 3))
        task.hand.get_contact_force_matrix.return_value = self.hand
        task.support.get_contact_force_matrix.return_value = self.support
        self.table = [0.275, 0.495, 0.8225]
        self.rim = [0, 0.6, 0.94881]
        self.rest = np.array([*self.rim, 0, 0, 0, 1])
        task.pose = lambda: self.rest

        def translate(delta, ticks, label):
            if label == "Lift":
                self.rest[2] += delta[1][2]
            return [label]

        def place(sim, goal):
            self.rest[:3] = goal
            return ["Lower lid"]

        sim.translate.side_effect = translate
        task.place = place
        self.support[0, 1, 2] = 5

    def test_table_rest_then_regrasp_and_rim_rest(self):
        self.assertEqual(Pot.actions, ("Lift Lid", "Lower Lid"))
        self.assertIn("Check rest", list(self.task.run(self.sim, 0)))
        np.testing.assert_allclose(self.rest[:3], self.table)
        self.task.regrasp.assert_not_called()
        self.support[0, :, 2] = [5, 0]
        self.assertIn("Check rest", list(self.task.run(self.sim, 1)))
        self.task.regrasp.assert_called_once_with(self.sim)
        np.testing.assert_allclose(self.rest[:3], self.rim)

    def test_reject_wrong_support_and_lingering_hand(self):
        for stage in (0, 1):
            with self.subTest(stage=stage):
                self.support[0, :, 2] = 0
                self.support[0, stage, 2] = 5
                with self.assertRaisesRegex(RuntimeError, "intended surface"):
                    list(self.task.run(self.sim, stage))
                self.support[0, :, 2] = 5
                self.hand[0, 0, 2] = 1
                with self.assertRaisesRegex(RuntimeError, "intended surface"):
                    list(self.task.run(self.sim, stage))
                self.hand.fill(0)

    def test_reject_two_finger_grip_and_tilted_lid(self):
        self.task.force.return_value[2] = 0
        with self.assertRaisesRegex(RuntimeError, "handle not secured"):
            list(self.task.run(self.sim, 0))
        self.task.force.return_value[2] = 2
        self.rest[3:] = [0.1, 0, 0, np.sqrt(0.99)]
        with self.assertRaisesRegex(RuntimeError, "not level"):
            list(self.task.run(self.sim, 0))


class PipetteTests(unittest.TestCase):
    def test_press_cycles_at_vial_then_above_visible_cap(self):
        self.assertEqual(Pipette.actions, ("Pick Up", "Press", "Dock"))
        stage = Usd.Stage.Open(str(ROOT / "scenes/sop_lab_pipetting.usda"))
        cap, tube, vial = [
            stage.GetPrimAtPath("/World/Objects/" + name)
            for name in ("tube_cap", "sample_tube", "reagent_vial")
        ]
        cache = UsdGeom.XformCache()
        poses = {
            i: np.array(cache.GetLocalToWorldTransform(prim).ExtractTranslation())
            for i, prim in enumerate((cap, tube, vial), 3)
        }
        bounds = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        cap_top = bounds.ComputeWorldBound(cap).ComputeAlignedRange().GetMax()[2]
        task = Pipette.__new__(Pipette)
        task.pose = poses.__getitem__
        task.grip = lambda: 2.0
        presses = []

        def carry(sim, goal, ticks, label, yaw=0):
            task.tip = lambda: np.array(goal)
            yield label

        def press(sim, label):
            presses.append((label, task.tip()))
            yield label

        task.carry, task.press = carry, press
        steps = list(task.run(None, 1))
        self.assertEqual([label for label, _ in presses], ["Aspirate", "Dispense"])
        np.testing.assert_allclose(presses[0][1], poses[5] + [0, 0, 0.093])
        np.testing.assert_allclose(presses[1][1][:2], poses[4][:2])
        self.assertAlmostEqual(presses[1][1][2] - cap_top, 0.006)
        self.assertEqual(steps.count("Lift clear"), 2)

    def test_each_press_requires_thumb_load_travel_and_spring_return(self):
        sim = MagicMock(target=np.zeros((2, 28)))
        sim.move.side_effect = lambda q, ticks, label: [label]
        task = Pipette.__new__(Pipette)
        task.pressure = MagicMock()
        for action in ("Aspirate", "Dispense"):
            for stroke, load, residual in ((0.008, 1, 0), (0.01, 0, 0), (0.01, 1, 0.004)):
                with self.subTest(action=action, stroke=stroke, load=load, residual=residual):
                    task.travel = MagicMock(side_effect=[stroke, residual])
                    task.pressure.get_contact_force_matrix.side_effect = [
                        np.array([load]),
                        np.zeros(1),
                    ]
                    with self.assertRaisesRegex(RuntimeError, "Button cycle incomplete"):
                        list(task.press(sim, action))
            task.travel = MagicMock(side_effect=[0.01, 0])
            task.pressure.get_contact_force_matrix.side_effect = [np.ones(1), np.zeros(1)]
            self.assertEqual(
                list(task.press(sim, action)), [action, "Hold", "Release button", "Spring return"]
            )

    def test_reject_labware_contact_or_off_station_press(self):
        task = Pipette.__new__(Pipette)
        task.obstacles = MagicMock()
        task.obstacles.get_contact_force_matrix.return_value = np.ones((1, 1, 3))
        with self.assertRaisesRegex(RuntimeError, "Contact with labware"):
            task.before_step()
        task.carry = MagicMock(return_value=[])
        task.press = MagicMock(return_value=["Press"])
        task.grip = lambda: 2.0
        task.tip = lambda: np.array([0.007, 0, 1])
        with self.assertRaisesRegex(RuntimeError, "off station"):
            list(task.station(None, [0, 0, 1], 0, 1, "Dispense"))


if __name__ == "__main__":
    unittest.main()
