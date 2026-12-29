"""Check the stacking motion and measured post-release criteria without starting Kit."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd
from scipy.spatial.transform import Rotation

from revobench.motion import forward
from revobench.stack import BARREL, HZ, SUBSTEPS, Stack, plan, verify_stack, verify_transfer
from revobench.tabletop.safety import SHOULDER_M
from tests.test_cover_bucket_pipette import robot


class StackVerification(unittest.TestCase):
    def setUp(self):
        # Independent centres from the three physical half-heights, in metres.
        self.poses = np.tile(
            [
                [0.05, 0.63, 0.8505, 0, 0, 0, 1],
                [0.05, 0.63, 0.9095, 0, 0, 0, 1],
                [0.05, 0.63, 0.9620, 0, 0, 0, 1],
            ],
            (HZ, 1, 1),
        )
        self.velocities = np.zeros((HZ, 3, 6))
        self.support = np.tile([2.49, 1.30, 0.54], (HZ, 1))
        self.touching = np.zeros(HZ, bool)

    def verify(self, count=3):
        return verify_stack(
            self.poses[:, :count],
            self.velocities[:, :count],
            self.support[:, :count],
            self.touching,
        )

    def test_both_released_stacks(self):
        self.assertAlmostEqual(self.verify(2)["height_mm"], 118)
        self.poses[:, 1, 0] += 0.0006
        self.poses[:, 1, 3:] = -Rotation.from_euler("z", 1, degrees=True).as_quat()
        self.poses[:, 2, 3:] = Rotation.from_euler("x", 0.2, degrees=True).as_quat()
        result = self.verify()
        self.assertAlmostEqual(result["height_mm"], 161)
        self.assertAlmostEqual(result["max_tilt_deg"], 0.2)
        self.assertAlmostEqual(result["max_yaw_error_deg"], 1)
        self.assertAlmostEqual(result["max_offset_mm"], 0.6)

    def test_sideways_and_inverted_end_faces(self):
        for block in range(3):
            for angle in [2, 90, 180]:
                with self.subTest(block=block, angle=angle):
                    self.poses[100, block, 3:] = Rotation.from_euler(
                        "y", angle, degrees=True
                    ).as_quat()
                    with self.assertRaisesRegex(RuntimeError, "face"):
                        self.verify()
                    self.poses[100, block, 3:] = [0, 0, 0, 1]

    def test_stripes_have_a_direction_even_on_symmetric_shapes(self):
        for block, angle in [(0, 90), (1, 180), (2, 90), (2, 4)]:
            with self.subTest(block=block, angle=angle):
                self.poses[:, block, 3:] = Rotation.from_euler("z", angle, degrees=True).as_quat()
                with self.assertRaisesRegex(RuntimeError, "stripes"):
                    self.verify()
                self.poses[:, block, 3:] = [0, 0, 0, 1]
        self.poses[:, :, 3:] = Rotation.from_euler("z", [-2, 0, 2], degrees=True).as_quat()
        with self.assertRaisesRegex(RuntimeError, "stripes"):
            self.verify()

    def test_offsets_cannot_accumulate_or_move_the_base(self):
        for offsets in ([0, 3, 0], [0, 1.4, 2.8], [3, 3, 3]):
            self.poses[:, :, 0] = 0.05 + np.array(offsets) * 0.001
            with self.subTest(offsets=offsets), self.assertRaises(RuntimeError):
                self.verify()

    def test_wrong_height_and_swapped_layers(self):
        self.poses[:, 2, 2] += 0.001
        with self.assertRaisesRegex(RuntimeError, "height"):
            self.verify()
        self.poses[:, 1:, 2] = [0.9525, 0.9000]
        with self.assertRaisesRegex(RuntimeError, "height"):
            self.verify()

    def test_no_transient_hand_support_or_loss_of_load(self):
        self.touching[5] = True
        with self.assertRaisesRegex(RuntimeError, "Hand"):
            self.verify()
        self.touching[:] = False
        for block in range(3):
            self.support[150, block] = 0
            with self.subTest(block=block), self.assertRaisesRegex(RuntimeError, "support"):
                self.verify()
            self.support[150, block] = 1

    def test_velocity_and_slow_drift(self):
        for component, speed in [(0, 0.01), (5, 0.1)]:
            self.velocities[230, 2, component] = speed
            with self.subTest(component=component), self.assertRaises(RuntimeError):
                self.verify()
            self.velocities[:] = 0
        self.poses[:, 1, 1] += np.linspace(0, 0.001, HZ)
        with self.assertRaisesRegex(RuntimeError, "drifted"):
            self.verify()

    def test_invalid_or_incomplete_evidence(self):
        with self.assertRaisesRegex(RuntimeError, "window"):
            verify_stack(self.poses[1:], self.velocities[1:], self.support[1:], self.touching[1:])
        self.poses[0, 1, 3:] = 0
        with self.assertRaisesRegex(RuntimeError, "rotation"):
            self.verify()
        self.poses[0, 1, 3] = np.nan
        with self.assertRaisesRegex(RuntimeError, "measurements"):
            self.verify()


class StackMotion(unittest.TestCase):
    def test_horizontal_barrel_and_stripe_in_scene(self):
        scene = Path(__file__).resolve().parents[1] / "src/revobench/scenes/stack_blocks.usda"
        stage = Usd.Stage.Open(str(scene))
        body = stage.GetPrimAtPath("/World/Objects/object_2_primitive_cylinder")
        q = body.GetAttribute("xformOp:orient").Get()
        axes = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
        np.testing.assert_allclose(axes[:, 2], [-1, 0, 0], atol=1e-6)
        np.testing.assert_allclose(axes[:, 1], [0, 1, 0], atol=1e-6)
        np.testing.assert_allclose(
            body.GetAttribute("xformOp:translate").Get(), [0.184, 0.558, 0.846981], atol=1e-6
        )

    def test_grip_and_support_must_be_continuous_through_the_turn(self):
        pitch = np.array([0, 0, 0, 20, 45, 70, 90, 90, 90, 90])
        step = np.arange(len(pitch))
        desk, base = step < 2, step >= 7
        grip = (step >= 1) & (step <= 8)
        cylinder = Rotation.from_euler("y", pitch - 90, degrees=True).as_quat()
        hand = Rotation.from_euler("y", pitch, degrees=True) * Rotation.from_quat(BARREL[1])

        def check():
            return verify_transfer(desk, base, grip, cylinder, hand.as_quat())

        result = check()
        self.assertEqual(result["cylinder_grasps"], 1)
        self.assertEqual(result["airborne_steps"], 5)
        for mask, i in [(desk, 4), (grip, 4), (base, 8), (grip, 7)]:
            mask[i] = ~mask[i]
            with self.subTest(step=i), self.assertRaises(RuntimeError):
                check()
            mask[i] = ~mask[i]
        cylinder[6] = cylinder[5]
        with self.assertRaisesRegex(RuntimeError, "in the air"):
            check()

    def test_action_order_and_tactile_targets(self):
        self.assertEqual(Stack.actions, ("Stack Cylinder", "Stack Cube"))
        self.assertEqual(Stack.targets, ("object_2_primitive_cylinder", "object_1_primitive_cube"))
        self.assertEqual(Stack.target, Stack.targets[0])
        task = Stack.__new__(Stack)
        task.sim = object()
        task.completed = 0
        with self.assertRaisesRegex(RuntimeError, "cylinder"):
            next(task.run(task.sim, 1))

    def test_cylinder_cannot_start_upright_or_backwards(self):
        task = Stack.__new__(Stack)
        task.sim = object()
        task.completed = 0
        cylinder = MagicMock()
        task.blocks = [None, cylinder, None]
        for axis, angle in [("x", 0), ("x", 90), ("x", 180), ("y", 90), ("y", -89)]:
            rotation = Rotation.from_euler(axis, angle, degrees=True).as_quat()
            cylinder.get_transforms.return_value = np.array([np.r_[0.184, 0.558, 0.847, rotation]])
            with self.subTest(angle=angle), self.assertRaisesRegex(RuntimeError, "painted end"):
                next(task.run(task.sim, 0))

    def test_transport_requires_load_on_thumb_and_two_other_pads(self):
        task = Stack.__new__(Stack)
        sim = task.sim = MagicMock(home=np.zeros((2, 28)), target=np.zeros((2, 28)))
        task.completed = 1
        for digits in [("thumb", "middle"), ("middle", "ring", "little")]:
            loads = {f"right_{finger}_DIP_Link": 0.5 for finger in digits}
            task.sample = lambda forces=loads: task.loads.update(forces)
            with (
                self.subTest(digits=digits),
                patch("revobench.stack.plan", return_value=[("Lift", sim.home[1], True)]),
                self.assertRaisesRegex(RuntimeError, "Grip slipped"),
            ):
                next(task.run(sim, 1))

    def test_bounded_motion_with_loaded_uprighting_and_withdrawal(self):
        sim = robot()
        links, axes, mount = sim.arms[1]
        for index in (0, 1):
            rows = plan(sim, index)
            labels, commands, carrying = zip(*rows)
            right = np.stack(commands)
            self.assertEqual(right.shape[1], 28)
            self.assertTrue(np.all(right >= sim.bounds[1, :, 0]))
            self.assertTrue(np.all(right <= sim.bounds[1, :, 1]))
            speed = np.diff(np.vstack([sim.target[1], right]), axis=0) * HZ / SUBSTEPS
            self.assertLessEqual(abs(speed).max(), 2)
            arms = np.stack([forward(links, axes, q[:7] - sim.home[1, :7]) for q in right])
            self.assertLessEqual(arms[:, 3, 2, 3].max(), SHOULDER_M)
            palms = arms[:, -1] @ mount
            loaded = np.asarray(carrying)
            self.assertLess(palms[loaded, 2, 0].max(), 0)
            self.assertGreater(palms[loaded, 2, 1].min(), -0.05)
            if index == 0:
                roll = np.array(labels) == "Turn upright"
                phases = [s for i, s in enumerate(labels) if i == 0 or labels[i - 1] != s]
                self.assertEqual(phases.count("Grasp"), 1)
                self.assertEqual(phases.count("Release"), 1)
                self.assertEqual(np.count_nonzero(np.diff(loaded)), 2)
                np.testing.assert_allclose(np.ptp(right[loaded, 7:], axis=0), 0, atol=1e-12)
                self.assertTrue(loaded[roll].all())
                self.assertLess(palms[roll, 2, 0][0], -0.85)
                self.assertGreater(palms[roll, 2, 1].min(), 0)
                self.assertGreater(palms[roll, 2, 1][-1], 0.95)
            seat = np.array(labels) == "Seat"
            self.assertTrue(seat.any() and loaded[seat].all())
            self.assertTrue(np.all(right[seat] == right[seat][0]))
            rest = np.array(labels) == "Check stack"
            self.assertGreaterEqual(rest.sum() * SUBSTEPS, (index + 1) * HZ)
            self.assertFalse(loaded[rest].any())
            self.assertTrue(np.all(right[rest] == right[-1]))
            sim.target[1] = right[-1]
        np.testing.assert_allclose(sim.target, sim.home)

    def test_linear_substeps_only_change_robot_targets(self):
        hand = MagicMock()
        task = Stack.__new__(Stack)
        task.previous = np.zeros((2, 28))
        task.sim = SimpleNamespace(
            hand=hand, ids=np.arange(56).reshape(2, 28), target=np.ones((2, 28))
        )
        task.drive = np.empty((1, 56), np.float32)
        task.instances = np.zeros(1, np.int32)
        task.part = 0
        task.sample = MagicMock()
        for i in range(1, SUBSTEPS + 1):
            task.before_step()
            np.testing.assert_allclose(task.drive, i / SUBSTEPS)
        self.assertEqual(hand.set_dof_position_targets.call_count, 8)
        self.assertEqual(task.sample.call_count, 7)
