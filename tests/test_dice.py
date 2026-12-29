"""Exercise the packaged two-hand actor and the free dice without launching Kit."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

KIT = ("carb", "omni", "omni.physics", "omni.physx", "omni.physx.bindings._physx")
with patch.dict(sys.modules, {name: MagicMock() for name in KIT}):
    from revobench.dice import ARM, NORMALS, START, Dice, Policy

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class DiceTests(unittest.TestCase):
    def test_scene_and_free_colliders_agree(self):
        scene = Usd.Stage.Open(str(ROOT / "scenes/double_dice_reorient.usda"))
        physics = Usd.Stage.Open(str(ROOT / "models/double_dice_reorient_physics.usdc"))
        self.assertEqual({p.GetName() for p in physics.Traverse()}, {"die_a", "die_b"})
        for name in ("die_a", "die_b"):
            die = physics.GetPrimAtPath("/" + name)
            visible = scene.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(die.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertTrue(die.HasAPI(UsdPhysics.CollisionAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(die).GetKinematicEnabledAttr().Get())
            self.assertAlmostEqual(UsdPhysics.MassAPI(die).GetMassAttr().Get(), 0.025)
            self.assertEqual(
                UsdGeom.Xformable(die).GetLocalTransformation(),
                UsdGeom.Xformable(visible).GetLocalTransformation(),
            )
            size = UsdGeom.Cube(die).GetSizeAttr().Get()
            self.assertAlmostEqual(size, 0.028)
            vertices = np.concatenate(
                [
                    np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                    for prim in Usd.PrimRange(visible)
                    if prim.IsA(UsdGeom.Mesh)
                ]
            )
            np.testing.assert_allclose(np.ptp(vertices, axis=0), size)

    def test_shared_cpu_actor_all_faces(self):
        policy = Policy()
        self.assertEqual(policy.net.get_providers(), ["CPUExecutionProvider"])
        self.assertEqual(policy.net.get_session_options().intra_op_num_threads, 1)
        self.assertEqual(policy.net.get_inputs()[0].type, "tensor(double)")
        self.assertEqual(policy.net.get_inputs()[0].shape[-1], 13)
        self.assertEqual(policy.cfg["viewer_hz"], 2 * policy.cfg["control_hz"])
        for left, right in enumerate((1, 5, 3, 4, 2, 6), 1):
            policy.reset((left, right))
            up = NORMALS[[left - 1, right - 1]]
            q = policy.command(max(0, policy.roll[0] - 1), up)
            self.assertEqual(q.shape, (2, 21))
            np.testing.assert_array_equal(q[0], q[1])
            if left == 1:
                np.testing.assert_allclose(q[0], policy.cfg["pinch_rad"])
            else:
                self.assertGreater(np.max(np.abs(q[0] - START)), 0.2)
            np.testing.assert_array_equal(policy.error, 0)

    def test_measured_tilt_corrects_only_affected_hand(self):
        policy = Policy()
        policy.reset((4, 4))
        up = NORMALS[[3, 3]]
        step = policy.begin[0]
        level = policy.command(step, up)
        up[0] = [0.6, 0, -0.8]
        corrected = policy.command(step, up)
        self.assertFalse(np.allclose(level[0], corrected[0]))
        np.testing.assert_array_equal(level[1], corrected[1])
        policy.reset((4, 4))
        np.testing.assert_array_equal(policy.error, 0)

    def test_clearance_is_independent_of_the_other_die(self):
        policy = Policy()
        profiles = {}
        for left in range(1, 7):
            for right in range(1, 7):
                policy.reset((left, right))
                self.assertEqual(policy.offsets.shape, (max(policy.cfg["feedback_end"]), 2, 21))
                self.assertTrue(np.isfinite(policy.offsets).all())
                for side, face in enumerate((left, right)):
                    offsets = policy.offsets[:, side]
                    reference = profiles.setdefault((side, face), offsets.copy())
                    np.testing.assert_array_equal(offsets, reference)
                    if face == 1:
                        np.testing.assert_array_equal(offsets, 0)
                    else:
                        self.assertTrue((offsets[-1, [13, 17]] < 0).all())
                        self.assertGreater(np.abs(offsets[:, :13]).max(), 0)

    def test_another_turn_starts_a_fresh_episode_with_the_selected_faces(self):
        class Session:
            def __init__(self, stage, edits, scene, controller):
                self.setup = (stage, edits, scene, controller)
                self.clock = 0
                self.task = MagicMock()
                self.task.run.return_value = ["Cradling"]

        sim = Session.__new__(Session)
        sim.stage, sim.edits, sim.clock = object(), object(), 80
        sim.close = MagicMock()
        previous = Dice.__new__(Dice)
        previous.faces = (6, 3)
        self.assertEqual(list(previous.run(sim, 0)), ["Cradling"])
        sim.close.assert_called_once_with()
        self.assertEqual(sim.setup, (sim.stage, sim.edits, "double_dice_reorient", Dice))
        self.assertEqual(sim.task.faces, (6, 3))
        sim.task.run.assert_called_once_with(sim, 0)

    def test_turn_moves_fingers_only_and_checks_contact_and_face(self):
        self.assertEqual(Dice.actions, ("Turn",))
        self.assertEqual(Dice.faces, (2, 5))
        sim = MagicMock(clock=0, ids=np.arange(56).reshape(2, 28))
        sim.bounds = np.tile([-np.pi, np.pi], (2, 28, 1))
        sim.step.side_effect = lambda q, label: q.copy()
        task = Dice(sim)
        task.rotations = MagicMock(return_value=Rotation.from_euler("x", [90, -90], degrees=True))
        forces = np.ones((6, 1, 3))
        task.contacts.get_contact_force_matrix.return_value = forces
        commands = np.array(list(task.run(sim, 0)))
        arms = commands[:, :, :7]
        np.testing.assert_array_equal(arms, np.broadcast_to(ARM, arms.shape))
        self.assertTrue((np.ptp(commands[:, :, 7:], axis=0).max(axis=1) > 0.2).all())
        np.testing.assert_array_equal(commands[8::2], commands[9::2])
        self.assertEqual(task.up(), (2, 5))
        for die in task.dice:
            die.set_transforms.assert_not_called()
            die.set_velocities.assert_not_called()
        forces[:2] = 0
        with self.assertRaisesRegex(RuntimeError, "slipped"):
            list(task.run(sim, 0))
        forces[:] = 1
        task.faces = (5, 2)
        with self.assertRaisesRegex(RuntimeError, "off target"):
            list(task.run(sim, 0))
