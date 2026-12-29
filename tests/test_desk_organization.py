"""Guard release, retention and physical switch actuation in the desk scenes."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

with patch.dict(sys.modules, {"revobench.physics": MagicMock()}):
    from revobench.desk_glasses import DeskGlasses
    from revobench.desk_organization import DeskOrganization

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class DeskChecks(unittest.TestCase):
    def test_phone_approach_rejects_transient_contact(self):
        desk = DeskOrganization.__new__(DeskOrganization)
        desk.approaching_phone = True
        desk.force = MagicMock(return_value=np.zeros(3))
        desk.stands = MagicMock()
        forces = np.zeros((5, 3, 3))
        desk.stands.get_contact_force_matrix.return_value = forces
        desk.before_step()
        for stand in range(3):
            forces[1, stand, 0] = 0.01
            with self.assertRaisesRegex(RuntimeError, "stand"):
                desk.before_step()
            forces.fill(0)
        desk.force.return_value[2] = 0.01
        with self.assertRaisesRegex(RuntimeError, "before grip"):
            desk.before_step()
        desk.approaching_phone = False
        desk.before_step()

    def test_last_descent_contact_prevents_closing(self):
        desk = DeskOrganization.__new__(DeskOrganization)
        desk.items = [MagicMock() for _ in range(3)]
        desk.items[2].get_transforms.return_value = np.array([[0, 0, 0, 0, 0, 0, 1.0]])
        desk.approaching_phone = False
        desk.stands = MagicMock()
        desk.stands.get_contact_force_matrix.return_value = np.zeros((5, 3, 3))
        desk.force = MagicMock(return_value=np.zeros(3))
        sim = MagicMock()
        sim.home = np.zeros((2, 28))
        sim.palms.return_value = [np.eye(4), np.eye(4)]
        sim.shift.side_effect = lambda q, *_: q.copy()
        sim.move.side_effect = lambda _, ticks, phase: iter([phase])

        motion = desk.phone(sim)
        for phase in motion:
            self.assertEqual(desk.approaching_phone, phase in ("Approach", "Descend"))
            if phase == "Descend":
                # The final impulse arrives after the last before_step callback.
                desk.force.return_value[2] = 0.1
                break
        with self.assertRaisesRegex(RuntimeError, "before grip"):
            next(motion)
        self.assertFalse(desk.approaching_phone)

    def test_headband_needs_sustained_upward_support_before_relaxing(self):
        desk = DeskOrganization.__new__(DeskOrganization)
        desk.hp = MagicMock()
        forces = np.zeros((1, 2, 3))
        forces[0, 0, 0] = 1  # Grasp
        forces[0, 1, 0] = 5  # Lateral contact with the post
        desk.hp.get_contact_force_matrix.return_value = forces
        sim = MagicMock()
        sim.translate.side_effect = sim.move.side_effect = lambda _, n, phase: iter([phase] * n)
        pad = np.array([0.295, 0.635, 1.0617])
        desk.items = [MagicMock() for _ in range(6)]
        desk.items[5].get_transforms.return_value = np.array([[*pad, 0, 0, 0, 1]])
        with self.assertRaisesRegex(RuntimeError, "No support"):
            list(desk.seat_headphones(sim, pad))
        sim.move.assert_not_called()
        forces[0, 1, 2] = 2
        motion = desk.seat_headphones(sim, pad)
        self.assertEqual(next(motion), "Seat")
        forces[0, 1, 2] = 0
        with self.assertRaisesRegex(RuntimeError, "not supported"):
            list(motion)
        sim.hand.get_dof_positions.assert_not_called()

    def test_headphones_cannot_slide_and_settle_elsewhere(self):
        desk = DeskOrganization.__new__(DeskOrganization)
        desk.headphone_forces = MagicMock(return_value=(1.0, 2.0))
        pad = np.array([0.295, 0.635, 1.0617])
        pose = np.array([[*pad, 0, 0, 0, 1]])
        desk.items = [MagicMock() for _ in range(6)]
        desk.items[5].get_transforms.return_value = pose
        sim = MagicMock()
        sim.target = np.zeros((2, 28))
        sim.ids = np.arange(56).reshape(2, 28)
        sim.hand.get_dof_positions.return_value = np.zeros((1, 56))
        sim.translate.side_effect = sim.move.side_effect = lambda _, n, phase: iter([phase] * n)
        motion = desk.seat_headphones(sim, pad)
        for phase in motion:
            if phase == "Release":
                break
        self.assertEqual(phase, "Release")
        desk.headphone_forces.return_value = (0.0, 2.0)
        pose[0, 1] += 0.006
        with self.assertRaisesRegex(RuntimeError, "moved during release"):
            next(motion)

    def test_earcup_hulls_preserve_the_original_envelope_and_pose(self):
        sim = Usd.Stage.Open(str(ROOT / "models/desk_organization_physics.usdc"))
        source = Usd.Stage.Open(str(ROOT / "models/real2sim_desk_tidy_physics.usdc"))
        cache = UsdGeom.XformCache()
        for side in ("left", "right"):
            path = f"/over_ear_headphones/Colliders/hp_earcup_{side}"
            cup = sim.GetPrimAtPath(path)
            original = UsdGeom.Cylinder.Get(source, path)
            self.assertEqual(
                cache.GetLocalToWorldTransform(cup),
                cache.GetLocalToWorldTransform(original.GetPrim()),
            )
            self.assertTrue(UsdPhysics.CollisionAPI(cup).GetCollisionEnabledAttr().Get())
            hull = UsdPhysics.MeshCollisionAPI(cup)
            self.assertEqual(hull.GetApproximationAttr().Get(), "convexHull")
            xyz = np.asarray(UsdGeom.Mesh(cup).GetPointsAttr().Get(), dtype=float)
            self.assertEqual(xyz.shape, (128, 3))
            radii = np.linalg.norm(xyz[:, :2], axis=1)
            np.testing.assert_allclose(radii, original.GetRadiusAttr().Get())
            np.testing.assert_allclose(abs(xyz[:, 2]), original.GetHeightAttr().Get() / 2)

    def test_key_can_travel_and_return(self):
        stage = Usd.Stage.Open(str(ROOT / "models/desk_organization_physics.usdc"))
        display = Usd.Stage.Open(str(ROOT / "scenes/desk_organization.usda"))
        joint = UsdPhysics.PrismaticJoint.Get(stage, "/switch_travel")
        self.assertEqual(joint.GetBody1Rel().GetTargets(), ["/switch_key"])
        self.assertAlmostEqual(joint.GetLowerLimitAttr().Get(), -0.008)
        self.assertGreater(UsdPhysics.DriveAPI(joint, "linear").GetStiffnessAttr().Get(), 0)
        for name in DeskOrganization.targets:
            body = stage.GetPrimAtPath("/" + name)
            visible = display.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
            self.assertEqual(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(visible).GetLocalTransformation(),
            )

    def test_final_step_rechecks_earlier_placements(self):
        desk = DeskOrganization.__new__(DeskOrganization)
        desk.in_bin = MagicMock(return_value=True)
        desk.items = [MagicMock() for _ in range(6)]
        desk.stored = {i: np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]) for i in (2, 5)}
        for i, pose in desk.stored.items():
            desk.items[i].get_transforms.return_value = pose[None].copy()
        desk.off = True
        desk.check(4)
        for i, k in ((2, 0), (5, 6)):
            actual = desk.items[i].get_transforms.return_value
            actual[0, k] -= 0.03
            with self.assertRaises(RuntimeError):
                desk.check(4)
            actual[0, k] += 0.03
        desk.off = False
        with self.assertRaises(RuntimeError):
            desk.check(4)
        desk.off = True
        desk.in_bin.side_effect = [True, False]
        with self.assertRaises(RuntimeError):
            desk.check(4)

    def test_frame_must_be_folded_and_released_in_case(self):
        task = DeskGlasses.__new__(DeskGlasses)
        task.case = np.array([0, 0.335, 0.8225])
        task.forces = np.zeros((3, 2))
        task.obj = MagicMock()
        frame = np.array([[0.0, 0.343, 0.8427, -0.7071, 0.0, 0.0, 0.7071]])
        joints = np.zeros((1, 2))
        task.obj.get_root_transforms.return_value = frame
        task.obj.get_root_velocities.return_value = np.zeros((1, 6))
        task.obj.get_dof_positions.return_value = joints
        task.obj.get_dof_velocities.return_value = np.zeros_like(joints)
        self.assertTrue(task.stored())
        for arr, col in ((frame, 1), (joints, 1), (task.forces, 0)):
            arr[0, col] += 0.3
            self.assertFalse(task.stored())
            arr[0, col] -= 0.3
