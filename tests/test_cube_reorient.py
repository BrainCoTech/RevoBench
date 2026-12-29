"""Cube geometry, contact materials and closed-loop recovery without Kit."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdPhysics, UsdUtils
from scipy.spatial.transform import Rotation

from revobench import cube_solver as solver
from revobench.cube_policy import CubePolicy, phase_observations
from revobench.tabletop.safety import RIGID_MM, verify_motion
from tests.run_cube_contacts import Contacts

SRC = Path(__file__).resolve().parents[1] / "src/revobench"
IDENTITY = np.array([1.0, 0, 0, 0])


def controller():
    spec = importlib.util.spec_from_file_location(
        "revobench.cube_reorient", SRC / "cube_reorient.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"revobench.physics": MagicMock()}):
        spec.loader.exec_module(module)
    return module


def measured_poses(state):
    core = Rotation.from_euler("xyz", [0.4, -1.2, 1.5])
    centers = Rotation.from_rotvec(state[:6, None] * solver.NORMAL)
    pieces = solver.rotation(state[6:].reshape(-1, 4))
    world = Rotation.concatenate([core, core * centers, core * pieces])
    return np.c_[np.zeros((27, 3)), world.as_quat()].astype(np.float32)


class CubeRegression(unittest.TestCase):
    def test_shell_depth_and_peak_force_are_independent(self):
        contacts = Contacts({"finger"}, RIGID_MM)
        shell = ("finger", "corner", "rigid")
        contacts.record(1, shell, 0.5, 12)
        contacts.record(2, ("finger", "corner", "soft"), 4.2, 0.9)
        verify_motion(1.1, contacts.depths, contacts.robot)
        self.assertFalse(contacts.over_steps)
        # Even an isolated overlap that produces no normal impulse must fail.
        contacts.record(3, shell, 0.501, 0)
        contacts.record(3, shell, 0.508, 0)
        self.assertEqual(contacts.over_steps, {"hand": {3}})
        self.assertEqual(contacts.peaks["hand_mm"][:2], (0.508, 3))
        self.assertEqual(contacts.peaks["hand_N"][:2], (12, 1))
        with self.assertRaisesRegex(RuntimeError, "Rigid penetration"):
            verify_motion(1.1, contacts.depths, contacts.robot)

    def test_self_contact_counts_even_at_zero_depth_or_on_a_pad(self):
        for kind, depth, force in (("soft", -0.1, 0.01), ("rigid", 0.1, 0)):
            with self.subTest(kind=kind):
                contacts = Contacts({"index", "middle"}, RIGID_MM)
                pair = ("index", "middle", kind)
                contacts.record(1, pair, -0.2, 0)
                contacts.record(2, pair, depth, force)
                self.assertEqual(contacts.self_steps, {2})
                self.assertFalse(contacts.over_steps)
                with self.assertRaisesRegex(RuntimeError, "Robot self-collision"):
                    verify_motion(1.1, contacts.depths, contacts.robot)

    def rail_response(self, poses, omega):
        cls = controller().SingleCube
        task = cls.__new__(cls)
        task.sim = SimpleNamespace(clock=0)
        task.poses = lambda: poses
        task.cube = MagicMock()
        task.order = np.random.default_rng(11).permutation(27)
        task.torque = np.full((1, 27, 3), np.nan, np.float32)
        velocity = np.zeros((1, 27, 6), dtype=np.float32)
        velocity[0, task.order, 3:] = omega
        task.cube.get_link_velocities.return_value = velocity
        task.before_step()
        apply = task.cube.apply_forces_and_torques_at_position
        apply.assert_called_once()
        force, torque, point, _, world = apply.call_args.args
        self.assertIsNone(force)
        self.assertIsNone(point)
        self.assertTrue(world)
        tau = torque[0, task.order].astype(float)
        np.testing.assert_allclose(tau.sum(axis=0), 0, atol=1e-8)
        return tau

    def test_unpowered_rails_do_not_start_or_finish_a_face_turn(self):
        # Neither a stationary hand nor a rigid motion of the whole puzzle
        # should turn a face, even halfway between two legal configurations.
        state = solver.scramble(2, 2)
        for angle in (0.0, 0.37, -0.84, solver.QUARTER):
            poses = measured_poses(solver.turn(state, 0, angle))
            for spin in ([0, 0, 0], [0.7, -0.4, 1.1]):
                with self.subTest(angle=angle, spin=spin):
                    omega = np.tile(spin, (27, 1))
                    tau = self.rail_response(poses, omega)
                    np.testing.assert_array_equal(tau, 0)
                    self.assertEqual(np.sum(tau * omega), 0)

    def test_internal_reactions_cannot_power_an_allowed_face_turn(self):
        # Zero net torque alone is insufficient. Measure work on every link,
        # including the core, under both signs of relative angular velocity.
        state = solver.scramble(2, 2)
        normal = solver.NORMAL[0]
        pieces = solver.rotation(state[6:].reshape(-1, 4))
        layer = pieces.apply(solver.HOME) @ normal > 0.5
        for speed in (-1.7, 1.7):
            work = 0.0
            for angle in np.linspace(0.0, np.copysign(solver.QUARTER, speed), 13):
                poses = measured_poses(solver.turn(state, 0, angle))
                omega = np.tile([0.7, -0.4, 1.1], (27, 1))
                axis = Rotation.from_quat(poses[0, 3:]).apply(normal)
                omega[1] += speed * axis
                omega[7:][layer] += speed * axis
                power = float(np.sum(self.rail_response(poses, omega) * omega))
                self.assertLess(power, 0)
                work += power / 480
            self.assertLess(work, 0)

    def test_turn_r_scramble_and_measured_solution(self):
        state = solver.scramble(242886303, 3)
        poses = measured_poses(state)
        poses[::2, 3:] *= -1
        measured = solver.read_state(poses)
        self.assertEqual(solver.to_facelets(measured), solver.to_facelets(state))
        moves = solver.solve(measured)
        self.assertEqual(moves[0], (0, solver.QUARTER))
        for move in moves:
            measured = solver.turn(measured, *move)
        self.assertEqual(solver.to_facelets(measured), solver.SOLVED_FACELETS)

    def test_aligned_stickers_cannot_hide_a_single_bad_cubelet_contact(self):
        cls = controller().SingleCube
        task = cls.__new__(cls)
        task.sim = SimpleNamespace(clock=37, sim=MagicMock())
        task.cubelets = {11, 12}
        task.cube = MagicMock()
        solved = measured_poses(np.r_[np.zeros(6), np.tile(IDENTITY, 20)])
        task.poses = lambda: solved
        self.assertEqual(solver.to_facelets(solver.read_state(solved)), solver.SOLVED_FACELETS)

        def point(mm):
            return SimpleNamespace(separation=-mm / 1000, impulse=(0, 0, 0))

        headers = [
            SimpleNamespace(actor0=99, actor1=11, contact_data_offset=0, num_contact_data=1),
            SimpleNamespace(actor0=12, actor1=11, contact_data_offset=1, num_contact_data=2),
        ]
        points = [point(3.0), point(0.12), point(0.5)]
        task.sim.sim.get_contact_report.return_value = headers, points
        task.check_cube_contacts()
        for depth in (0.501, 7.025, np.inf, np.nan):
            with self.subTest(depth=depth):
                points[-1] = point(depth)
                with self.assertRaisesRegex(RuntimeError, "Cubelet penetration"):
                    task.before_step()
        task.cube.apply_forces_and_torques_at_position.assert_not_called()

    def test_corrupt_physics_sample_cannot_drive_rails_or_fake_alignment(self):
        cls = controller().SingleCube
        task = cls.__new__(cls)
        task.sim = SimpleNamespace(clock=0)
        task.cube = MagicMock()
        for link, value in ((0, np.nan), (7, 0), (26, np.inf), (slice(None), np.nan)):
            with self.subTest(link=link, value=value):
                poses = measured_poses(solver.scramble(242886303))
                poses[link, 3:] = value
                task.poses = MagicMock(return_value=poses)
                with self.assertRaisesRegex(RuntimeError, "PhysX cube pose"):
                    task.before_step()
                with self.assertRaisesRegex(RuntimeError, "PhysX cube pose"):
                    task.show()
                with self.assertRaisesRegex(RuntimeError, "PhysX cube pose"):
                    solver.read_state(poses)
        task.cube.apply_forces_and_torques_at_position.assert_not_called()

    def test_invalid_angular_velocity_cannot_feed_back_into_cube_torques(self):
        cls = controller().SingleCube
        task = cls.__new__(cls)
        task.sim = SimpleNamespace(clock=0)
        task.cube = MagicMock()
        task.order = list(range(27))
        task.poses = MagicMock(return_value=measured_poses(solver.scramble(242886303)))
        velocity = np.zeros((1, 27, 6), dtype=np.float32)
        velocity[0, 3, 5] = np.nan
        task.cube.get_link_velocities.return_value = velocity
        with self.assertRaisesRegex(RuntimeError, "PhysX cube velocity"):
            task.before_step()
        task.cube.apply_forces_and_torques_at_position.assert_not_called()

    def test_cube_pair_friction_without_high_finger_friction(self):
        stage = Usd.Stage.Open(str(SRC / "models/cube_reorient_physics.usdc"))
        cache = UsdUtils.StageCache.Get()
        sid = cache.Insert(stage)
        self.addCleanup(cache.Erase, sid)
        sim = SimpleNamespace(sid=sid, set_hand_friction=MagicMock())
        cube = stage.GetPrimAtPath("/CubeMaterial")
        table = stage.GetPrimAtPath("/Table/Surface")

        def friction(prim):
            return np.array(
                [
                    prim.GetAttribute("physics:staticFriction").Get(),
                    prim.GetAttribute("physics:dynamicFriction").Get(),
                ]
            )

        original = friction(cube)
        table_pair = original * friction(table)
        controller().contact_materials(sim)
        sim.set_hand_friction.assert_called_once_with(0.7, 0.7)
        hand = np.array(sim.set_hand_friction.call_args.args)
        for prim in (table, cube):
            self.assertEqual(prim.GetAttribute("physxMaterial:frictionCombineMode").Get(), "max")
            np.testing.assert_allclose(np.maximum(friction(prim), hand), 0.7)
        np.testing.assert_allclose(friction(cube), original**2)
        np.testing.assert_allclose(np.maximum(friction(cube), friction(table)), table_pair)
        self.assertFalse(stage.GetRootLayer().dirty)

    def test_cube_and_hand_keep_full_contact_reporting(self):
        for asset, count, root in (
            ("cube_reorient", 27, "/Cube"),
            ("revotron_cube", 66, "/revotron_bimanual/root_joint"),
        ):
            with self.subTest(asset=asset):
                stage = Usd.Stage.Open(str(SRC / f"models/{asset}_physics.usdc"))
                articulation = stage.GetPrimAtPath(root)
                self.assertTrue(
                    articulation.GetAttribute("physxArticulation:enabledSelfCollisions").Get()
                )
                base = root.split("/root_joint")[0]
                bodies = []
                for prim in Usd.PrimRange(stage.GetPrimAtPath(base)):
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        bodies.append(prim)
                        self.assertEqual(prim.GetAttribute("physxContactReport:threshold").Get(), 0)
                        self.assertTrue(
                            prim.GetAttribute("physxRigidBody:enableSpeculativeCCD").Get()
                        )
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        self.assertAlmostEqual(
                            prim.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                        )
                        self.assertEqual(prim.GetAttribute("physxCollision:restOffset").Get(), 0)
                self.assertEqual(len(bodies), count)

    def test_upside_down_face_has_finite_tilt(self):
        state = solver.scramble(973694259, 6)
        plan = solver.Tracker(state, IDENTITY)
        self.assertTrue(plan.turning)
        upside_down = np.array([0.0, 1, 0, 0])
        self.assertAlmostEqual(plan._error(upside_down).magnitude(), np.pi)
        self.assertTrue(np.isfinite(plan.features(upside_down, state)).all())

    def test_flip_ignores_quaternion_sign_and_recovers_a_wrong_turn(self):
        state = solver.scramble(242886303)
        plan = solver.Tracker(state, IDENTITY)
        self.assertFalse(plan.turning)
        wrong = solver.turn(state, 4, -solver.QUARTER)
        for step in range(1, 5):
            quat = (-1) ** step * IDENTITY
            plan.update(wrong, quat)
            self.assertEqual(plan.stalled(wrong, quat, 4), step == 4)
        self.assertEqual(plan.plan, solver.solve(wrong))
        self.assertFalse(plan.solved)

    def test_stalled_partial_turn_keeps_its_goal(self):
        state = solver.scramble(973694259, 6)
        plan = solver.Tracker(state, IDENTITY)
        goal = plan.goal_state.copy()
        partial = solver.turn(state, plan.face, 0.6)
        for step in range(5):
            plan.update(partial, IDENTITY)
            self.assertEqual(plan.stalled(partial, IDENTITY, 4), step == 4)
        np.testing.assert_array_equal(plan.goal_state, goal)
        self.assertEqual(plan.turn_count, 0)
        for _ in range(3):
            plan.update(goal, IDENTITY)
        self.assertEqual(plan.turn_count, 1)

    def test_turn_jitter_across_pi_does_not_restart_watchdog(self):
        state = solver.scramble(973694259, 6)
        plan = solver.Tracker(state, IDENTITY)
        plan.reference[plan.face] = np.pi - 0.01
        for step in range(1, 5):
            state[plan.face] = (-1) ** step * (np.pi - 0.01)
            plan.update(state, IDENTITY)
            self.assertEqual(plan.stalled(state, IDENTITY, 4), step == 4)

    def test_equivalent_center_phases_preserve_the_command_and_history(self):
        state = solver.scramble(242886303)
        features = solver.Tracker(state, IDENTITY).features(IDENTITY, state)
        obs = np.r_[np.arange(45), features, np.arange(21)]
        batch = phase_observations(obs)
        self.assertEqual(batch.shape, (24, 104))
        np.testing.assert_array_equal(batch, phase_observations(obs))
        np.testing.assert_array_equal(batch[:, :57], np.tile(obs[:57], (24, 1)))
        np.testing.assert_array_equal(batch[:, 69:], np.tile(obs[69:], (24, 1)))
        phases = batch[:, 63:69] + 1j * batch[:, 57:63]
        np.testing.assert_allclose(phases**4, np.exp(4j * state[None, :6]).repeat(24, 0))

    def test_policy_restart_uses_feedback_without_stale_hidden_state(self):
        policy = CubePolicy.__new__(CubePolicy)
        policy.hidden = object()
        policy.action = np.ones(21)
        q = np.linspace(0, 1, 21)
        policy.restart(q, 4)
        self.assertIsNone(policy.hidden)
        self.assertEqual(policy.warmup, 4)
        np.testing.assert_array_equal(policy.action, np.zeros(21))
        np.testing.assert_array_equal(policy.target, q)
        self.assertFalse(np.shares_memory(policy.target, q))
