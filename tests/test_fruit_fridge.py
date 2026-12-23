"""Check scene composition, contact selection and false positives without starting Kit."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

with patch.dict(sys.modules, {"revobench.physics": MagicMock()}):
    from revobench.fridge_drinks import PLACES, FridgeDrinks, glide
    from revobench.fruit_basket import FRUIT, FruitBasket, contained
    from revobench.open_fridge import HANDLE, OpenFridge

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


def stages(name):
    return (
        Usd.Stage.Open(str(ROOT / f"scenes/{name}.usda")),
        Usd.Stage.Open(str(ROOT / f"models/{name}_physics.usdc")),
    )


class Fruit(unittest.TestCase):
    def test_open_basket_and_five_free_fruit(self):
        self.assertEqual(FruitBasket.actions, ("Fill Basket",))
        display, sim = stages("fruit_basket")
        self.assertTrue(display.GetPrimAtPath("/World/Table").IsActive())
        self.assertEqual(len(set(FRUIT)), 5)
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in sim.Traverse()))
        for name in (*FRUIT, "basket"):
            body = sim.GetPrimAtPath("/" + name)
            model = display.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
            self.assertEqual(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(model).GetLocalTransformation(),
            )
            self.assertTrue(model.GetChild("skin").IsA(UsdGeom.Mesh))
        walls = [
            c for c in sim.GetPrimAtPath("/basket").GetChildren() if c.GetName().startswith("wall_")
        ]
        self.assertEqual(len(walls), 4)
        for wall in walls:
            self.assertTrue(wall.HasAPI(UsdPhysics.CollisionAPI))
            xy = np.asarray(UsdGeom.Mesh(wall).GetPointsAttr().Get())[:, :2]
            self.assertTrue(np.any((xy.min(0) > 0.11) | (xy.max(0) < -0.11)))

    def test_whole_fruit_below_rim_inside_taper(self):
        inside = np.array([[0, 0, 0.014], [0.144, 0.115, 0.096]])
        self.assertTrue(contained(inside))
        for point in [[0, 0, 0.117], [0, 0, 0.003], [0.17, 0, 0.025], [0, -0.15, 0.06]]:
            self.assertFalse(contained(np.vstack([inside, point])))

    def test_must_be_carried_and_settled_in_measured_basket_frame(self):
        task = FruitBasket.__new__(FruitBasket)
        task.items = [MagicMock() for _ in range(6)]
        for obj in task.items:
            obj.get_velocities.return_value = np.zeros((1, 6))
        # Basket rotated by a quarter turn and displaced on the table.
        poses = np.tile([0.31, 0.42, 0.86, 0, 0, 0, 1], (6, 1))
        poses[-1, 2] = 0.8235
        poses[-1, 3:] = Rotation.from_euler("z", 90, degrees=True).as_quat()
        poses[0, 1] += 0.144
        task.poses = lambda: poses
        task.hulls = [np.array([[0, 0, -0.019], [0, 0, 0.023]])] * 5
        task.forces = lambda: np.zeros((5, 2, 5))
        task.carried = np.ones(5, dtype=bool)
        self.assertTrue(task.stable())
        task.carried[-1] = False
        self.assertFalse(task.stable())
        task.carried[-1] = True
        task.items[2].get_velocities.return_value[0, 0] = 0.25
        self.assertFalse(task.stable())
        task.items[2].get_velocities.return_value[0, 0] = 0
        poses[-1, 3:] = [0, 0, 0, 1]
        self.assertFalse(task.stable())


class Fridge(unittest.TestCase):
    def test_floor_scene_and_passive_upper_hinge(self):
        self.assertEqual(OpenFridge.actions, ("Open Fridge",))
        display, sim = stages("open_fridge")
        self.assertFalse(display.GetPrimAtPath("/World/Table").IsActive())
        self.assertFalse(sim.GetPrimAtPath("/Table"))
        self.assertTrue(display.GetPrimAtPath("/World/Fridge"))
        door = sim.GetPrimAtPath("/Door")
        self.assertFalse(UsdPhysics.RigidBodyAPI(door).GetKinematicEnabledAttr().Get())
        self.assertTrue(sim.GetPrimAtPath("/Door/handle/shape").HasAPI(UsdPhysics.CollisionAPI))
        (joint,) = (p for p in sim.Traverse() if p.IsA(UsdPhysics.Joint))
        hinge = UsdPhysics.RevoluteJoint(joint)
        self.assertEqual(hinge.GetBody1Rel().GetTargets(), [door.GetPath()])
        self.assertEqual(hinge.GetAxisAttr().Get(), "Z")
        self.assertEqual(hinge.GetLowerLimitAttr().Get(), 0)
        self.assertEqual(hinge.GetUpperLimitAttr().Get(), 106)
        drive = UsdPhysics.DriveAPI(joint, "angular")
        self.assertEqual(drive.GetStiffnessAttr().Get(), 0)
        self.assertEqual(drive.GetTargetVelocityAttr().Get(), 0)
        self.assertGreater(drive.GetDampingAttr().Get(), 0)

    def test_count_only_contacts_on_handle_of_rotated_door(self):
        task = OpenFridge.__new__(OpenFridge)
        task.contact = MagicMock()
        rotation = Rotation.from_euler("z", 38, degrees=True)
        pivot = np.array([0.7, 0.72, 0])
        task.pose = lambda: np.r_[pivot, rotation.as_quat()]
        # Thumb on the bar, index on the panel, middle on a bracket, ring on the bar.
        points = pivot + rotation.apply(
            HANDLE + np.array([[0.011, 0, 0], [0, 0.05, 0], [0, 0, -0.176], [0, 0.011, 0.02]])
        )
        counts = np.zeros((1, 15), dtype=int)
        starts = counts.copy()
        counts[0, [2, 5, 8, 11]] = 1
        starts[0, [2, 5, 8, 11]] = np.arange(4)
        task.contact.get_contact_data.return_value = (
            -np.arange(1, 5)[:, None],
            points,
            None,
            None,
            counts,
            starts,
        )
        np.testing.assert_allclose(task.grip_forces(), [1, 0, 0, 4, 0])

    def test_door_must_stay_open_without_hand_support(self):
        t = OpenFridge.__new__(OpenFridge)
        t.door, t.contact = MagicMock(), MagicMock()
        t.closed = Rotation.from_euler("z", -15, degrees=True)
        t.pose = lambda: np.r_[0, 0, 0, Rotation.from_euler("z", angle, degrees=True).as_quat()]
        t.door.get_velocities.return_value = np.zeros((1, 6))
        t.contact.get_contact_force_matrix.return_value = np.zeros((1, 15, 3))
        angle = 44
        self.assertTrue(t.released())
        angle = 30
        self.assertFalse(t.released())
        angle = 44
        t.door.get_velocities.return_value[0, 5] = 0.12
        self.assertFalse(t.released())
        t.door.get_velocities.return_value[0, 5] = 0
        t.contact.get_contact_force_matrix.return_value[0, 5, 2] = 0.25
        self.assertFalse(t.released())


class Drinks(unittest.TestCase):
    def test_spline_rounds_a_corner_without_stopping_or_overshooting(self):
        sim = MagicMock()
        sim.target = np.zeros(2)
        sim.step.side_effect = lambda q, label: q
        frames = np.array(list(glide(sim, (24, [1, 0], "Reach"), (24, [1, 1], "Lift"))))
        self.assertEqual(frames.shape, (48, 2))
        np.testing.assert_allclose(frames[-1], [1, 1])
        self.assertTrue(np.all((frames >= 0) & (frames <= 1 + 1e-12)))
        velocity = np.diff(np.vstack([sim.target, frames]), axis=0)
        self.assertTrue(np.all(velocity[23:25] > 0.01))
        self.assertLess(np.abs(velocity[[0, -1]]).max(), 0.001)

    def test_tabletop_fridge_has_two_free_bottles(self):
        view, sim = stages("fridge_drinks")
        self.assertTrue(view.GetPrimAtPath("/World/Table").IsActive())
        self.assertEqual(
            FridgeDrinks.actions, ("Open Door", "Take Orange", "Take Lime", "Close Door")
        )
        self.assertEqual(FridgeDrinks.targets, ("door", "orange", "lime", "door"))
        (joint,) = (p for p in sim.Traverse() if p.IsA(UsdPhysics.Joint))
        self.assertEqual(UsdPhysics.RevoluteJoint(joint).GetBody1Rel().GetTargets(), ["/Door"])
        drive = UsdPhysics.DriveAPI(joint, "angular")
        self.assertEqual(drive.GetStiffnessAttr().Get(), 0)
        self.assertEqual(drive.GetTargetVelocityAttr().Get(), 0)
        for name in ("orange", "lime"):
            body = sim.GetPrimAtPath("/" + name)
            skin = view.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
            self.assertAlmostEqual(UsdPhysics.MassAPI(body).GetMassAttr().Get(), 0.245)
            self.assertEqual(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(skin).GetLocalTransformation(),
            )

    def test_both_bottles_must_stay_upright_and_supported(self):
        task = FridgeDrinks.__new__(FridgeDrinks)
        angle = 80
        task.angle = lambda: angle
        task.door, task.contact = MagicMock(), MagicMock()
        task.door.get_velocities.return_value = np.zeros((1, 6))
        task.contact.get_contact_force_matrix.return_value = np.zeros((1, 15, 3))
        task.shelf = np.array([[-0.006, 0.627, 0.8605], [0.103, 0.627, 0.8605]])
        poses = np.array([[*xyz, 0, 0, 0, 1] for xyz in task.shelf])
        task.poses = lambda: poses
        task.drinks = [MagicMock(), MagicMock()]
        for body in task.drinks:
            body.get_velocities.return_value = np.zeros((1, 6))
        task.robot = MagicMock()
        task.robot.get_contact_force_matrix.return_value = np.zeros((5, 1, 3))
        task.support = MagicMock()
        loads = np.zeros((2, 2, 3))
        task.support.get_contact_force_matrix.return_value = loads
        loads[:, 0, 2] = 2.4
        self.assertTrue(task.settled(0))
        with self.assertRaisesRegex(RuntimeError, "both bottles"):
            next(task.run(None, 3))
        for i in range(2):
            poses[i, :3] = PLACES[i]
            self.assertFalse(task.settled(i + 1))
            loads[i, :, 2] = [0, 2.4]
            self.assertTrue(task.settled(i + 1))
        self.assertFalse(task.settled(2, closed=True))
        angle = 0.1
        self.assertTrue(task.settled(2, closed=True))
        task.door.get_velocities.return_value[0, 5] = 0.12
        self.assertFalse(task.settled(2, closed=True))
        task.door.get_velocities.return_value[0, 5] = 0
        task.contact.get_contact_force_matrix.return_value[0, 2, 0] = 1.0
        self.assertFalse(task.settled(2, closed=True))
        task.contact.get_contact_force_matrix.return_value.fill(0)
        poses[0, 3:] = Rotation.from_euler("x", 90, degrees=True).as_quat()
        self.assertFalse(task.settled(2, closed=True))
        angle = 80
        self.assertFalse(task.settled(2))
