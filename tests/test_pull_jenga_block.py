"""Exercise the Jenga episode variants and probe without starting Isaac Sim."""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pxr import Usd, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench import jenga
from tests.test_cover_bucket_pipette import robot


class JengaEpisodes(unittest.TestCase):
    def test_default_and_seeded_selection(self):
        self.assertEqual(jenga.loose_slot(), "b_3_1")
        self.assertEqual(jenga.Jenga.actions, ("Probe", "Extract", "Stack"))
        self.assertEqual(jenga.Jenga.robot, "tabletop_revotron")
        before = random.getstate()
        samples = [jenga.loose_slot(seed=i) for i in range(32)]
        self.assertEqual(samples, [jenga.loose_slot(seed=i) for i in range(32)])
        self.assertEqual(set(samples), set(jenga.SLOTS))
        self.assertGreater(len(set(samples)), 1)
        self.assertEqual(random.getstate(), before)
        with self.assertRaises(ValueError):
            jenga.loose_slot(slot=jenga.DEFAULT_SLOT, seed=0)
        with self.assertRaises(ValueError):
            jenga.tower("b_0_0")

    def test_same_wood_and_geometry_in_each_episode(self):
        scene = jenga.MODELS.parent / "scenes" / "pull_jenga_block.usda"
        visual = Usd.Stage.Open(str(scene))
        # Reuse the visual stage to catch stale references after changing slots.
        for slot in (*jenga.SLOTS, jenga.DEFAULT_SLOT):
            stage = jenga.tower(slot)
            jenga.set_models(visual, visual.GetSessionLayer(), slot)
            blocks = [p for p in stage.Traverse() if p.GetName().startswith("b_")]
            self.assertEqual(len(blocks), 21)
            self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse()))
            for block in blocks:
                with self.subTest(slot=slot, block=block.GetName()):
                    self.assertTrue(block.HasAPI(UsdPhysics.RigidBodyAPI))
                    loose = block.GetName() == slot
                    model = visual.GetPrimAtPath("/World/Objects/" + block.GetName())
                    for key in ("xformOp:translate", "xformOp:orient"):
                        self.assertEqual(
                            block.GetAttribute(key).Get(), model.GetAttribute(key).Get()
                        )
                    self.assertTrue(block.GetAttribute("physics:rigidBodyEnabled").Get())
                    self.assertFalse(block.GetAttribute("physics:kinematicEnabled").Get())
                    self.assertFalse(block.GetAttribute("physxRigidBody:disableGravity").Get())
                    mesh = block.GetChild("block_mesh")
                    self.assertEqual(mesh.GetAttribute("physxCollision:restOffset").Get(), 0)
                    self.assertEqual(
                        mesh.GetAttribute("physics:approximation").Get(), "boundingCube"
                    )
                    points = mesh.GetAttribute("points").Get()
                    visible = model.GetChild("Model").GetChild("block_mesh")
                    self.assertEqual(points, visible.GetAttribute("points").Get())
                    size = np.ptp(np.asarray(points, dtype=float), axis=0)
                    np.testing.assert_allclose(size, [0.105, 0.035, 0.0204 if loose else 0.021])
                    mass = 500 * np.prod(size)
                    self.assertAlmostEqual(block.GetAttribute("physics:mass").Get(), mass)
                    np.testing.assert_allclose(
                        block.GetAttribute("physics:centerOfMass").Get(), [0, 0, size[2] / 2]
                    )
                    inertia = mass / 12 * (np.sum(size**2) - size**2)
                    np.testing.assert_allclose(
                        block.GetAttribute("physics:diagonalInertia").Get(), inertia
                    )
                    material = mesh.GetRelationship("material:binding:physics").GetTargets()
                    self.assertEqual(list(map(str, material)), ["/loose" if loose else "/wood"])
        self.assertFalse(visual.GetRootLayer().dirty)

    def test_seeded_session_attaches_matching_assets_without_revealing_the_slot(self):
        def attach(stage, edits, scene, controller):
            self.assertIs(controller, jenga.Jenga)
            self.assertEqual(controller.target, jenga.DEFAULT_SLOT)
            physics = Usd.Stage.CreateInMemory()
            layer = jenga.MODELS / f"{scene}_physics.usdc"
            physics.GetRootLayer().subLayerPaths = [str(layer)]
            return physics

        scene = Usd.Stage.Open(str(jenga.MODELS.parent / "scenes" / "pull_jenga_block.usda"))
        seed = next(i for i in range(32) if jenga.loose_slot(seed=i) != jenga.DEFAULT_SLOT)
        with patch.dict("sys.modules", {"revobench.physics": SimpleNamespace(Manipulation=attach)}):
            for value in (seed, None):
                sim = jenga.create_session(scene, scene.GetSessionLayer(), seed=value)
                name = jenga.loose_slot(seed=value)
                block = sim.GetPrimAtPath(f"/{name}/block_mesh")
                self.assertEqual(
                    block.GetRelationship("material:binding:physics").GetTargets(), ["/loose"]
                )
                model = scene.GetPrimAtPath(f"/World/Objects/{name}/Model/block_mesh")
                self.assertEqual(
                    block.GetAttribute("points").Get(), model.GetAttribute("points").Get()
                )

    def test_wood_friction(self):
        stage = jenga.tower(jenga.DEFAULT_SLOT)
        for name, static, dynamic in (("/loose", 0.53, 0.45), ("/wood", 0.65, 0.56)):
            material = stage.GetPrimAtPath(name)
            self.assertAlmostEqual(material.GetAttribute("physics:staticFriction").Get(), static)
            self.assertAlmostEqual(material.GetAttribute("physics:dynamicFriction").Get(), dynamic)
            self.assertEqual(
                material.GetAttribute("physxMaterial:frictionCombineMode").Get(), "average"
            )

    def test_release_requires_upright_block_intact_tower_and_no_grip(self):
        stage = jenga.tower(jenga.DEFAULT_SLOT)
        blocks = [p for p in stage.Traverse() if p.GetName().startswith("b_")]
        start = np.array([p.GetAttribute("xformOp:translate").Get() for p in blocks])
        i = [p.GetName() for p in blocks].index(jenga.DEFAULT_SLOT)
        poses = np.column_stack((start, np.tile([0, 0, 0, 1], (len(start), 1))))
        poses[i, :3] = [-0.0102, 0.52, 1.022]
        poses[i, 3:] = Rotation.from_euler("y", 90, degrees=True).as_quat()
        jenga.check_tower(poses, start, i, 0)
        with self.assertRaisesRegex(RuntimeError, "Tower unstable"):
            jenga.check_tower(poses, start, i, 0.5)
        for row, component, value in (
            (i, 2, 0.875),
            (i, slice(3, None), [0, 0, 0, 1]),
            (0, 0, 0.15),
            (0, 2, 0.8),
        ):
            changed = poses.copy()
            changed[row, component] = value
            with self.assertRaisesRegex(RuntimeError, "Tower unstable"):
                jenga.check_tower(changed, start, i, 0)


class Probe(unittest.TestCase):
    def setUp(self):
        self.task = jenga.Jenga.__new__(jenga.Jenga)
        self.task.slot = 0
        self.task.ids = list(range(len(jenga.SLOTS)))
        self.task.start = np.zeros((len(self.task.ids), 3))
        self.sim = SimpleNamespace(home=np.zeros((2, 28)))
        self.sim.shift = lambda q, delta: q.copy()
        self.sim.move = self.move
        self.sim.translate = self.translate
        self.translations = []

    def move(self, q, ticks, label):
        self.sim.target = q
        yield label

    def translate(self, delta, ticks, label):
        self.translations.append((np.array(delta), ticks, label))
        yield label

    def test_drive_interpolates_each_target_over_eight_physics_steps(self):
        self.task.sim = self.sim
        self.task.previous = self.sim.home.copy()
        self.task.drive = np.empty((1, 56), dtype=np.float32)
        self.task.instances = np.array([0], dtype=np.int32)
        self.sim.ids = np.arange(56).reshape(28, 2).T
        samples = []

        def record(drive, instances):
            np.testing.assert_array_equal(instances, [0])
            samples.append(drive[0, self.sim.ids].copy())

        self.sim.hand = SimpleNamespace(set_dof_position_targets=record)
        delta = np.linspace(-0.02, 0.02, 56).reshape(2, 28)
        for tick in range(2):
            self.sim.target = (tick + 1) * delta
            for step in range(8):
                self.sim.clock = 8 * tick + step
                self.task.before_step()
        np.testing.assert_allclose(samples, np.arange(1, 17)[:, None, None] * delta / 8)

    def test_probe_requires_motion_and_unloading(self):
        for resistance, travel in ((0.2, -0.0006), (0.01, 0.0)):
            with self.subTest(resistance=resistance, travel=travel):
                self.translations.clear()
                self.task.force = Mock(return_value=np.array([[resistance, 0.015]]))
                self.task.pose = lambda x=travel: [
                    -0.012 if self.translations else (x, -0.0006)[self.task.slot]
                ]
                labels = list(self.task.run(self.sim, 0))
                self.assertEqual(self.task.target, "b_3_0")
                self.assertGreaterEqual(labels.count("Pushing"), 60)

    def test_push_follows_slot_axis_and_withdraws_slowly(self):
        self.task.force = lambda: np.zeros((1, len(jenga.SLOTS)))
        self.task.pose = Mock(side_effect=[[-0.0006], [-0.012]])
        list(self.task.run(self.sim, 0))
        self.assertEqual(self.task.target, "b_3_1")
        push = np.array([d for d, n, label in self.translations if label == "Pushing" and n == 1])
        np.testing.assert_array_equal(push[:, 0], 0)
        np.testing.assert_array_equal(push[:, 1, 1:], 0)
        speed = -60 * push[:, 1, 0]
        self.assertAlmostEqual(speed.sum() / 60, 0.01625)
        self.assertTrue(np.all((speed >= 0) & (speed < 0.025)))
        self.assertGreaterEqual(np.count_nonzero(speed == speed.max()), 45)
        self.assertLess(np.max(np.abs(np.diff(speed, prepend=0, append=0))) * 60, 0.15)
        withdrawal = self.translations[len(push) :]
        # Peak derivative of the quintic easing used by Manipulation.translate.
        for delta, ticks, _ in withdrawal:
            self.assertLess(1.875 * np.linalg.norm(delta) * 60 / ticks, 0.05)
        self.assertTrue(withdrawal)
        self.assertTrue(all(d[1, 0] > 0 for d, _, _ in withdrawal))

    def test_probe_joint_speed_limits_for_both_slots(self):
        # Use the packaged arm frames and real IK. Only the resistance and
        # block displacement are supplied in place of contact feedback.
        for i, slot in enumerate(jenga.SLOTS):
            with self.subTest(slot=slot):
                sim = robot()
                stage = jenga.tower(slot)
                self.task.start = np.array(
                    [
                        stage.GetPrimAtPath("/" + name).GetAttribute("xformOp:translate").Get()
                        for name in jenga.SLOTS
                    ]
                )
                resistance = np.ones((1, len(jenga.SLOTS)))
                resistance[0, i] = 0
                self.task.force = Mock(return_value=resistance)
                self.task.pose = Mock(side_effect=[[-0.0006], [-0.012]])
                labels, commands = [], [sim.home]
                for label in self.task.probe(sim):
                    labels.append(label)
                    commands.append(sim.target.copy())
                self.assertEqual(self.task.target, slot)
                speed = np.abs(np.rad2deg(np.diff(commands, axis=0) * 60))
                self.assertLessEqual(speed[:, :, :4].max(), 150)
                self.assertLessEqual(speed[:, :, 4:].max(), 240)
                self.assertLessEqual(speed[np.array(labels) == "Pushing", :, :4].max(), 110)

    def test_never_push_a_loaded_row(self):
        self.task.force = lambda: np.ones((1, len(jenga.SLOTS)))
        self.task.pose = lambda: np.zeros(3)
        with self.assertRaisesRegex(RuntimeError, "No loose block"):
            list(self.task.run(self.sim, 0))
        self.assertFalse(self.translations)

    def test_abort_if_exposure_is_outside_edge_pinch_range(self):
        self.task.force = lambda: np.zeros((1, len(jenga.SLOTS)))
        for x in (-0.009, -0.047):
            with self.subTest(x=x):
                self.task.pose = Mock(side_effect=[[-0.0006], [x]])
                with self.assertRaisesRegex(RuntimeError, "pinch reach"):
                    list(self.task.run(self.sim, 0))

    def test_draw_requires_all_three_pads_on_the_selected_block(self):
        self.task.slot = 1
        self.task.pose = lambda: np.array([-0.012, 0.4844, 0.8855, 0, 0, 0, 1])
        for missing in (1, 2, 3):
            with self.subTest(missing=missing), patch.object(
                jenga, "grasp_pose", return_value=self.sim.home.copy()
            ):
                forces = np.ones((4, 2))
                forces[missing, 1] = 0
                self.task.force = Mock(return_value=forces)
                self.translations.clear()
                with self.assertRaisesRegex(RuntimeError, "Edge pinch failed"):
                    list(self.task.run(self.sim, 1))
                self.assertFalse(any(d[0, 0] < 0 for d, _, _ in self.translations))

    def test_regrip_requires_a_successful_draw(self):
        self.task.force = lambda: np.ones((4, 2))
        self.task.pose = lambda: np.array([-0.012, 0.52, 0.8855, 0, 0, 0, 1])
        with patch.object(jenga, "grasp_pose", return_value=self.sim.home.copy()) as grasp:
            with self.assertRaisesRegex(RuntimeError, "slipped during draw"):
                list(self.task.run(self.sim, 1))
        grasp.assert_called_once()
        self.assertEqual(self.translations[-1][2], "Drawing out")
