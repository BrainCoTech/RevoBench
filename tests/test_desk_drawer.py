"""Offline checks for the drawer rail, the obstruction and the release conditions."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

with patch.dict(sys.modules, {"revobench.physics": MagicMock()}):
    from revobench.desk_drawer import CLOSED, SLOTS, TRAVEL, DeskDrawer

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class DrawerTests(unittest.TestCase):
    def test_only_the_drawer_is_constrained(self):
        view = Usd.Stage.Open(str(ROOT / "scenes/desk_drawer.usda"))
        sim = Usd.Stage.Open(str(ROOT / "models/desk_drawer_physics.usdc"))
        for name in set(DeskDrawer.targets):
            model = view.GetPrimAtPath("/World/Objects/" + name)
            body = sim.GetPrimAtPath("/" + name)
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
            self.assertEqual(
                UsdGeom.Xformable(model).GetLocalTransformation(),
                UsdGeom.Xformable(body).GetLocalTransformation(),
            )
        (joint,) = [p for p in sim.Traverse() if p.IsA(UsdPhysics.Joint)]
        slide = UsdPhysics.PrismaticJoint(joint)
        self.assertEqual(slide.GetAxisAttr().Get(), "Y")
        self.assertEqual(slide.GetBody0Rel().GetTargets(), ["/Cabinet"])
        self.assertEqual(slide.GetBody1Rel().GetTargets(), ["/drawer"])
        self.assertAlmostEqual(slide.GetLowerLimitAttr().Get(), -TRAVEL)
        self.assertEqual(slide.GetUpperLimitAttr().Get(), 0)
        drive = UsdPhysics.DriveAPI(joint, "linear")
        self.assertEqual(drive.GetStiffnessAttr().Get(), 0)
        self.assertEqual(drive.GetTargetVelocityAttr().Get(), 0)

        # The paper's center intersects the volume swept by the drawer front.
        paper = sim.GetPrimAtPath("/paper_ball_2").GetAttribute("xformOp:translate").Get()
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
        front = cache.ComputeWorldBound(sim.GetPrimAtPath("/drawer/fascia")).ComputeAlignedRange()
        self.assertTrue(front.Contains(paper + Gf.Vec3d(0, TRAVEL, 0)))
        self.assertFalse(front.Contains(paper))

    def test_aligned_but_unsupported_or_unreleased_items_fail(self):
        task = DeskDrawer.__new__(DeskDrawer)
        task.items = [MagicMock() for _ in range(4)]
        for body in task.items:
            body.get_velocities.return_value = np.zeros((1, 6))
        poses = np.zeros((4, 7))
        poses[:, 6] = 1
        poses[0, :3] = [0.435, 0.455, 0.865]
        poses[1, :3] = [0, CLOSED, 0.84]
        poses[2:, :3] = poses[1, :3] + SLOTS
        task.poses = lambda: poses
        loads = np.zeros((3, 1, 3))
        loads[:, 0, 2] = [0.177, 0.45, 1.11]
        task.support = MagicMock()
        task.support.get_contact_force_matrix.return_value = loads
        force = np.zeros((4, 10))
        task.force = lambda: force
        task.check(4)
        for a, key, value in (
            (force, (3, 5), 1.0),
            (loads, (0, 0, 2), 0),
            (loads, (1, 0, 2), 0),
            (poses, (0, 0), 0.125),
            (poses, (1, 1), CLOSED - TRAVEL),
            (poses, (2, 0), SLOTS[1, 0]),
        ):
            with self.subTest(key=key):
                original = a[key]
                a[key] = value
                with self.assertRaises(RuntimeError):
                    task.check(4)
                a[key] = original
