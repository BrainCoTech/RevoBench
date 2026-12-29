"""The lid starts on the cup and both loose utensils must be released in the tray."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

with patch.dict(sys.modules, {"revobench.physics": MagicMock()}):
    import revobench.cup as cup_task
    from revobench.desk_cup import SEATS, DeskCup

from revobench import ROBOT

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class TeaService(unittest.TestCase):
    def test_standalone_layers_match_the_cup_and_rack_surfaces(self):
        sim = Usd.Stage.Open(str(ROOT / "models/desk_cup_physics.usdc"))
        scene = Usd.Stage.Open(str(ROOT / "scenes/desk_cup.usda"))
        self.assertFalse(sim.GetRootLayer().GetExternalReferences())
        self.assertFalse(scene.GetRootLayer().subLayerPaths)
        self.assertTrue(scene.GetPrimAtPath("/World/Detail").IsA(UsdGeom.Camera))
        self.assertTrue(sim.GetPrimAtPath("/Table/Surface").HasAPI(UsdPhysics.MaterialAPI))

        def points(root, collision):
            cache = UsdGeom.XformCache()
            for p in Usd.PrimRange(root):
                if p.IsA(UsdGeom.Mesh):
                    if collision:
                        self.assertTrue(p.HasAPI(UsdPhysics.CollisionAPI))
                        offset = p.GetAttribute("physxCollision:contactOffset").Get()
                        self.assertAlmostEqual(offset, 0.00025)
                        self.assertEqual(p.GetAttribute("physxCollision:restOffset").Get(), 0)
                    xf = np.asarray(cache.GetLocalToWorldTransform(p))
                    yield np.asarray(p.GetAttribute("points").Get()) @ xf[:3, :3] + xf[3, :3]

        for path, name, mass in (("/cup", "cup_forest_green", 0.2), ("/rack", "cup_holder", 1)):
            body = sim.GetPrimAtPath(path)
            visible = scene.GetPrimAtPath("/World/Objects/" + name)
            self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
            self.assertAlmostEqual(UsdPhysics.MassAPI(body).GetMassAttr().Get(), mass)
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            np.testing.assert_allclose(
                np.concatenate(list(points(body, True))),
                np.concatenate(list(points(visible, False))),
                atol=1e-5,
                rtol=0,
            )
        cup = sim.GetPrimAtPath("/cup/mesh13")
        self.assertTrue(cup.GetAttribute("physxConvexDecompositionCollision:shrinkWrap").Get())

    def test_wide_view_keeps_the_whole_tray_in_frame(self):
        scene = Usd.Stage.Open(str(ROOT / "scenes/desk_cup.usda"))
        view = scene.GetRootLayer().customLayerData["cameraSettings"]["Perspective"]
        camera = Gf.Matrix4d().SetLookAt(view["position"], view["target"], Gf.Vec3d.ZAxis())
        tray = scene.GetPrimAtPath("/World/Objects/tea_tray")
        box = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(tray).ComputeAlignedRange()
        for i in range(8):
            x, y, z = camera.Transform(box.GetCorner(i))
            scale = 1280 * 23.5 / (24 * -z)
            self.assertGreaterEqual(min(640 - abs(x) * scale, 416 - abs(y) * scale), 80)

    def test_visible_targets_and_free_lid(self):
        physics = Usd.Stage.Open(str(ROOT / "models/desk_cup_physics.usdc"))
        display = Usd.Stage.Open(str(ROOT / "scenes/desk_cup.usda"))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in physics.Traverse()))
        for name in DeskCup.targets:
            self.assertTrue(display.GetPrimAtPath("/World/Objects/" + name))
        for name in ("scoop", "lid", "tea_tray"):
            body = physics.GetPrimAtPath("/" + name)
            visible = display.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
            self.assertEqual(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(visible).GetLocalTransformation(),
            )
        bounds = UsdGeom.BBoxCache(0, ["default"])
        cup, lid = (
            bounds.ComputeWorldBound(physics.GetPrimAtPath(p)).ComputeAlignedRange()
            for p in ("/cup", "/lid")
        )
        self.assertLess(abs(lid.GetMin()[2] - cup.GetMax()[2]), 0.002)
        for i in (0, 1):
            self.assertLess(lid.GetMin()[i], cup.GetMin()[i])
            self.assertGreater(lid.GetMax()[i], cup.GetMax()[i])

    def test_wrong_compartment_and_hand_support_block_hanging(self):
        task = DeskCup.__new__(DeskCup)
        task.initial = np.array([0.31, 0.619, 0.8225])
        points = [task.initial + seat for seat in SEATS] + [task.initial]
        task.position = lambda i: (points[i], Rotation.identity())
        forces = np.array([[0.19, 0.0, 0.0, 0.0, 0.0], [0.31, 0.0, 0.0, 0.0, 0.0]])
        task.forces = lambda: forces
        task.check_tray(2)
        forces[1, 3] = 0.2
        with self.assertRaises(RuntimeError):
            task.check_tray(2)
        forces[1, 3] = 0
        points[0], points[1] = points[1], points[0]
        with self.assertRaises(RuntimeError):
            task.check_tray(2)

    def test_lid_and_scoop_colliders_include_the_visible_trim(self):
        physics = Usd.Stage.Open(str(ROOT / "models/desk_cup_physics.usdc"))
        display = Usd.Stage.Open(str(ROOT / "scenes/desk_cup.usda"))
        cache = UsdGeom.XformCache()

        def vertices(body, *, colliders=False):
            for prim in Usd.PrimRange(body):
                if prim.IsA(UsdGeom.Mesh) and (
                    not colliders or prim.HasAPI(UsdPhysics.CollisionAPI)
                ):
                    matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
                    pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                    yield pts @ matrix[:3, :3] + matrix[3, :3]

        for name in ("lid", "scoop"):
            body = physics.GetPrimAtPath("/" + name)
            visible = display.GetPrimAtPath("/World/Objects/" + name)
            collision = np.concatenate(list(vertices(body, colliders=True)))
            surface = np.concatenate(list(vertices(visible)))
            self.assertEqual(set(map(tuple, collision)), set(map(tuple, surface)))

    def test_main_view_includes_arms_and_all_objects(self):
        stage = Usd.Stage.Open(str(ROOT / "scenes/desk_cup.usda"))
        settings = stage.GetRootLayer().customLayerData["cameraSettings"]
        self.assertEqual(settings["boundCamera"], "/OmniverseKit_Persp")
        view = settings["Perspective"]
        camera = Gf.Matrix4d().SetLookAt(view["position"], view["target"], Gf.Vec3d.ZAxis())
        box = UsdGeom.BBoxCache(0, ["default", "render"])
        subjects = list(stage.GetPrimAtPath("/World/Objects").GetChildren())
        robot = stage.GetPrimAtPath(ROBOT)
        for side in ("L", "R"):
            for part in ("Link1", "Link4", "Link7"):
                subjects.append(robot.GetChild(f"{part}_{side}"))
        for subject in subjects:
            with self.subTest(subject=subject.GetName()):
                bounds = box.ComputeWorldBound(subject).ComputeAlignedRange()
                for i in range(8):
                    x, y, z = camera.Transform(bounds.GetCorner(i))
                    self.assertLess(max(abs(x), abs(y) * 16 / 9) * 23.5, -z * 12)


class Grasp(unittest.TestCase):
    def setUp(self):
        sim = MagicMock()
        sim.meta.link_names = [
            "right_hand_base_link",
            "right_index_PIP_Link",
            *(f"right_{name}_DIP_Link" for name in ("thumb", "index", "middle", "ring", "little")),
        ]
        self.task = cup_task.Cup(sim)
        self.task.start = np.array([0.125, 0.47, 0.822])
        self.pose = np.array([[*self.task.start, 0, 0, 0, 1]])
        self.task.cup.get_transforms.return_value = self.pose
        self.loads = np.zeros(1 + len(sim.meta.link_names))
        self.task.forces = lambda: self.loads

    def test_pad_grasp_preserves_materials_and_rejects_palm_and_proximal_loads(self):
        self.task.sim.hand.set_material_properties.assert_not_called()
        self.task.cup.set_material_properties.assert_not_called()
        self.loads[self.task.tips] = [3, 0.8, 0.7, 0.7, 0.6]
        self.task.check_closure()
        for link in (1, 2):
            self.loads[link] = 0.01
            with self.assertRaisesRegex(RuntimeError, "force"):
                self.task.check_closure()
            self.loads[link] = 0
        self.loads[self.task.tips[0]] = 6
        with self.assertRaisesRegex(RuntimeError, "force"):
            self.task.check_closure()

    def test_closure_rejects_table_drag(self):
        self.pose[0, 0] += 0.00051
        with self.assertRaisesRegex(RuntimeError, "slid"):
            self.task.check_closure()

    def test_carry_turns_during_the_rise_and_stays_below_the_height_limit(self):
        offset = np.array([0.089, -0.107, 0.064])
        self.task.palm = lambda: (self.task.start + offset, Rotation.identity())
        self.task.sim.target = np.zeros((2, 28))
        centers, axes = [], []

        def record_goal(sim, seed, point, rotation):
            centers.append(point - rotation.apply(offset))
            axes.append(rotation.apply([0, 0, 1]))
            return sim.target

        tip = np.array([0.002, 0.47, 1.122])
        axis = np.array([1.0, 0.0, -0.112])
        axis /= np.linalg.norm(axis)
        with patch.object(cup_task, "reach", record_goal):
            next(self.task.carry(tip, axis))
        centers = np.asarray(centers)
        self.assertLessEqual(centers[:, 2].max(), 1.15)
        mid = len(centers) // 2
        self.assertTrue(self.task.start[2] < centers[mid, 2] < centers[-1, 2])
        self.assertTrue(0.2 < -axes[mid] @ axis < 0.95)
        np.testing.assert_allclose(axes[-1], -axis, atol=1e-6)

    def test_release_requires_stable_branch_support_without_the_hand(self):
        self.pose[0, 2] += 0.29
        self.task.capture = lambda: (0.02, 0.04, self.loads[0])
        self.loads[0] = 1.8
        self.assertEqual(len(list(self.task.verify())), 165)
        self.loads[0] = 0
        with self.assertRaisesRegex(RuntimeError, "lost support"):
            list(self.task.verify())
        self.loads[0] = 1.8
        self.loads[self.task.tips[0]] = 0.3
        with self.assertRaisesRegex(RuntimeError, "lost support"):
            list(self.task.verify())
        self.loads[self.task.tips[0]] = 0
        with self.assertRaisesRegex(RuntimeError, "still moving"):
            for tick, _ in enumerate(self.task.verify()):
                self.pose[0, 0] = self.task.start[0] + 0.004 * np.sin(tick / 10)
