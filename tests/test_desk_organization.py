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
