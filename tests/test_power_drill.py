"""Regression checks for the free drill, physical gauge and measured skill holds."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from revobench import power_drill as drill

ROOT = Path(drill.__file__).parent
HOLD = 2 * drill.HZ


class DrillAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Usd.Stage.Open(str(ROOT / "scenes/power_drill.usda"))
        cls.physics = Usd.Stage.Open(str(ROOT / "models/power_drill_physics.usdc"))

    def test_opening_view(self):
        settings = self.scene.GetRootLayer().customLayerData["cameraSettings"]
        self.assertEqual(settings["boundCamera"], "/OmniverseKit_Persp")
        view = settings["Perspective"]
        self.assertGreater(np.linalg.norm(np.subtract(view["position"], view["target"])), 1.8)
        self.assertNotIn("focalLength", view)

    def test_free_bodies_and_matching_surfaces(self):
        cache = UsdGeom.XformCache()
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in self.physics.Traverse()))
        for name, mass, parts in (
            ("power_drill", 0.60, {"geometry/mesh", "shank", "pilot"}),
            ("drill_board", 0.35, {"panel", "shoe", "rule"}),
        ):
            visible = self.scene.GetPrimAtPath(f"/World/Objects/{name}/Model")
            body = self.physics.GetPrimAtPath("/" + name)
            rigid = UsdPhysics.RigidBodyAPI(body)
            self.assertTrue(rigid.GetRigidBodyEnabledAttr().Get())
            self.assertFalse(rigid.GetKinematicEnabledAttr().Get())
            self.assertFalse(body.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertAlmostEqual(UsdPhysics.MassAPI(body).GetMassAttr().Get(), mass)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0.0)
            for root in (visible, body):
                meshes = {
                    str(p.GetPath().MakeRelativePath(root.GetPath()))
                    for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)
                }
                self.assertEqual(meshes, parts)
            for part in parts:
                mesh = self.physics.GetPrimAtPath(body.GetPath().AppendPath(part))
                visual = self.scene.GetPrimAtPath(visible.GetPath().AppendPath(part))
                self.assertEqual(cache.GetLocalToWorldTransform(mesh), cache.GetLocalToWorldTransform(visual))
                for attr in ("points", "faceVertexIndices", "faceVertexCounts"):
                    self.assertEqual(mesh.GetAttribute(attr).Get(), visual.GetAttribute(attr).Get())
                self.assertTrue(UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get())
                approx = UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get()
                self.assertEqual(approx, "convexDecomposition" if part == "geometry/mesh" else "convexHull")
                self.assertEqual(mesh.GetAttribute("physxCollision:restOffset").Get(), 0.0)
                mat, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial("physics")
                material = UsdPhysics.MaterialAPI(mat.GetPrim())
                static = material.GetStaticFrictionAttr().Get()
                dynamic = material.GetDynamicFrictionAttr().Get()
                self.assertTrue(0 < dynamic <= static <= 1.0)

    def test_pilot_point_and_gauge_height(self):
        tool = self.physics.GetPrimAtPath("/power_drill")
        pilot = UsdGeom.Mesh(tool.GetChild("pilot"))
        points = np.asarray(pilot.GetPointsAttr().Get()) * tool.GetAttribute("xformOp:scale").Get()
        np.testing.assert_allclose(points[np.argmin(points[:, 0])], drill.TIP, atol=1e-7)
        board = self.physics.GetPrimAtPath("/drill_board")
        top = UsdGeom.Mesh(board.GetChild("panel"))
        self.assertEqual(np.asarray(top.GetPointsAttr().Get())[:, 2].max(), 0.0)
        rule = UsdGeom.Mesh(board.GetChild("rule"))
        xyz = np.asarray(rule.GetPointsAttr().Get())[np.asarray(rule.GetFaceVertexIndicesAttr().Get())]
        uv = np.asarray(UsdGeom.PrimvarsAPI(rule).GetPrimvar("st").Get())
        with Image.open(ROOT / "textures/power_drill_board.png") as atlas:
            # Fit the authored face-varying UVs on both sides of the scale.
            for sign in (-1, 1):
                face = np.isclose(xyz[:, 1], sign * 0.004).reshape(-1, 3).all(1).repeat(3)
                z = xyz[face, 2]
                pixels = (1 - uv[face, 1]) * atlas.height
                row = np.polyval(np.polyfit(z, pixels, 1), drill.HEIGHT)
                self.assertAlmostEqual(row, 320.0, places=3)
                stripe = atlas.getpixel((1680, round(row)))
                self.assertEqual(stripe, (205, 48, 34))
                self.assertNotEqual(atlas.getpixel((1680, round(row) - 16)), stripe)


class DrillChecks(unittest.TestCase):
    def test_drive_and_observation_cover_all_eight_substeps(self):
        task = drill.PowerDrill.__new__(drill.PowerDrill)
        sent, measured = [], []
        home = np.zeros((2, 28))
        command = drill.target(home, drill.GRIP, drill.HOLD)
        hand = SimpleNamespace(set_dof_position_targets=lambda q, ids: sent.append(q.copy()))
        sim = SimpleNamespace(hand=hand, ids=np.arange(56).reshape(2, 28), clock=0, target=command)
        task.sim, task.previous = sim, home
        task.drive, task.instance = np.empty((1, 56)), np.zeros(1, int)
        task.sample = lambda: measured.append(sim.clock)

        def tick(sim):
            for _ in range(8):
                task.before_step()
                sim.clock += 1
            yield "Closing"

        task.pickup = tick
        self.assertEqual(next(task.run(sim, 0)), "Closing")
        self.assertEqual(measured, list(range(1, 9)))
        np.testing.assert_allclose(np.vstack(sent), np.arange(1, 9)[:, None] * command.ravel() / 8)

    def test_palm_contact_is_rejected_even_below_the_rigid_budget(self):
        task = drill.PowerDrill.__new__(drill.PowerDrill)
        header = SimpleNamespace(
            actor0="left_hand_base_link", actor1="power_drill", collider0=0, collider1=1,
            num_contact_data=1, contact_data_offset=0,
        )
        point = SimpleNamespace(impulse=(0, 0, 0), normal=(0, 0, 1), separation=-0.0001)
        task.sim = SimpleNamespace(
            clock=1, sim=SimpleNamespace(get_contact_report=lambda: ([header], [point])),
            hand=SimpleNamespace(get_link_transforms=lambda: np.zeros((1, 3, 7))),
        )
        task.palm, task.elbows, task.elbow = 0, [1, 2], 0
        task.tools, task.boards, task.palms, task.speeds, task.depths = [], [], [], [], {}
        task.drill = task.board = SimpleNamespace(
            get_transforms=lambda: np.zeros((1, 7)), get_velocities=lambda: np.zeros((1, 6)),
        )
        with patch.object(drill, "collider", lambda actor, shape: (actor, False)):
            with self.assertRaisesRegex(RuntimeError, "left_hand_base_link"):
                task.sample()

    def test_aim_relative_to_board_for_every_substep(self):
        basis = Rotation.from_euler("xyz", [0.1, 0.15, 0.45])
        tool = basis * Rotation.from_euler("y", -np.pi / 2)
        origin = np.array([-0.08, 0.6, 0.85])
        board = np.tile(np.r_[origin, basis.as_quat()], (HOLD, 1))
        pos = origin + basis.apply([0, 0, 0.055]) - tool.apply(drill.TIP)
        poses = np.tile(np.r_[pos, tool.as_quat()], (HOLD, 1))
        self.assertAlmostEqual(drill.check_alignment(poses, board), 0.0)
        with self.assertRaises(RuntimeError):
            drill.check_alignment(poses[:-1], board[:-1])
        poses[13, 0] += 0.003
        with self.assertRaises(RuntimeError):
            drill.check_alignment(poses, board)

    def test_grasp_requires_opposition_and_web_towards_motor(self):
        task = drill.PowerDrill.__new__(drill.PowerDrill)
        task.grasp, task.sim, task.result = 0, SimpleNamespace(clock=2), {}
        task.tools = np.tile([0, 0, 0, 0, 0, 0, 1], (2, 1))
        task.palms = np.tile([0, 0, 0, 1, 0, 0, 0], (2, 1))
        task.loads = np.tile([1, 1, 1, 0, 0, 0], (2, 1))
        task.check_grip()
        for digit in (0, 2):
            task.loads[1, digit] = 0
            with self.assertRaises(RuntimeError):
                task.check_grip()
            task.loads[1, digit] = 1
        task.palms[1, 3:] = [0, 0, 0, 1]
        with self.assertRaises(RuntimeError):
            task.check_grip()

    def test_release_requires_two_seconds_standing_free_on_table(self):
        start = np.array([-0.35, 0.52, 0.93])
        upright = Rotation.from_euler("x", np.pi / 2)
        poses = np.tile(np.r_[start, upright.as_quat()], (HOLD, 1))
        palm = poses[:, :3] + [0.25, 0, 0]
        force = np.tile([0, 0, 0, 0, 0, 5.89], (HOLD, 1))
        speed = np.zeros(HOLD)
        self.assertEqual(drill.check_release(poses, palm, force, start, speed), 0.0)
        with self.assertRaises(RuntimeError):
            drill.check_release(poses[1:], palm[1:], force[1:], start, speed[1:])
        for values, index, value in (
            (force, (15, 0), 0.2), (force, (21, 5), 0), (speed, 4, 0.03),
            (poses, (30, 0), start[0] + 0.004), (palm, (40, 0), start[0]),
        ):
            old = values[index]
            values[index] = value
            with self.assertRaises(RuntimeError):
                drill.check_release(poses, palm, force, start, speed)
            values[index] = old


if __name__ == "__main__":
    unittest.main()
