"""Check the spring tongs and the acceptance conditions without starting Isaac Sim."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdPhysics

with patch.dict(
    sys.modules,
    {
        name: MagicMock()
        for name in ("revobench.physics", "revobench.pipette", "scipy.spatial.transform")
    },
):
    from revobench.bun_weighing import TARGETS, BunWeighing

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class Buns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layer = Usd.Stage.Open(str(ROOT / "models/bun_weighing_physics.usdc"))

    def test_whole_buns_on_tared_pan(self):
        display = Usd.Stage.Open(str(ROOT / "scenes/bun_weighing.usda"))
        total = 0
        for i, goal in enumerate(TARGETS, 1):
            path = f"/bun_{i}"
            bun = self.layer.GetPrimAtPath(path)
            self.assertTrue(bun.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(bun).GetKinematicEnabledAttr().Get())
            self.assertTrue(bun.GetChild("bun").HasAPI(UsdPhysics.CollisionAPI))
            obj = display.GetPrimAtPath("/World/Objects" + path)
            self.assertEqual(
                obj.GetAttribute("xformOp:translate").Get(),
                bun.GetAttribute("xformOp:translate").Get(),
            )
            total += 1000 * UsdPhysics.MassAPI(bun).GetMassAttr().Get()
            self.assertAlmostEqual(total, goal, places=4)
            self.assertEqual(BunWeighing.parse_grams(f" {goal} "), goal)
        for text in ("", "0", "13", "35", "36.1", "51", "-12", "12g"):
            with self.assertRaises(ValueError):
                BunWeighing.parse_grams(text)
        pan = self.layer.GetPrimAtPath("/Balance/pan_slide")
        k = UsdPhysics.DriveAPI(pan, "linear").GetStiffnessAttr().Get()
        scale = BunWeighing.__new__(BunWeighing)
        scale.pan, scale.tare = 0, -0.007
        self.assertAlmostEqual(scale.net([scale.tare - 0.036 * 9.81 / k]), 36)

    def test_passive_free_tongs(self):
        handle = self.layer.GetPrimAtPath("/Tongs/handle")
        self.assertTrue(handle.HasAPI(UsdPhysics.ArticulationRootAPI))
        self.assertTrue(handle.GetAttribute("physxArticulation:enabledSelfCollisions").Get())
        joints = [UsdPhysics.Joint(p) for p in self.layer.Traverse() if p.IsA(UsdPhysics.Joint)]
        for j in joints:
            bodies = j.GetBody0Rel().GetTargets() + j.GetBody1Rel().GetTargets()
            self.assertFalse(any(str(p).startswith("/bun_") for p in bodies))
            if any(str(p).startswith("/Tongs/") for p in bodies):
                self.assertEqual(len(bodies), 2)
                self.assertTrue(all(str(p).startswith("/Tongs/") for p in bodies))
                self.assertFalse(j.GetPrim().IsA(UsdPhysics.FixedJoint))
        for sign, side in ((-1, "left"), (1, "right")):
            joint = UsdPhysics.RevoluteJoint.Get(self.layer, f"/Tongs/{side}_pin")
            self.assertEqual(joint.GetAxisAttr().Get(), "Y")
            self.assertEqual(joint.GetBody0Rel().GetTargets(), [handle.GetPath()])
            self.assertEqual(str(joint.GetBody1Rel().GetTargets()[0]), f"/Tongs/{side}")
            limits = [joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
            self.assertEqual(limits, sorted([0, sign * 17]))
            drive = UsdPhysics.DriveAPI(joint.GetPrim(), "angular")
            self.assertLess(sign * drive.GetTargetPositionAttr().Get(), 0)
            self.assertGreater(drive.GetStiffnessAttr().Get(), 0)
            self.assertGreater(drive.GetDampingAttr().Get(), 0)
        press = UsdPhysics.PrismaticJoint.Get(self.layer, "/Tongs/stroke")
        self.assertAlmostEqual(press.GetLowerLimitAttr().Get(), -0.01)
        drive = UsdPhysics.DriveAPI(press.GetPrim(), "linear")
        self.assertEqual(drive.GetTargetPositionAttr().Get(), 0)
        self.assertGreater(drive.GetStiffnessAttr().Get(), 0)

    def test_no_step_past_empty_or_full(self):
        task = BunWeighing.__new__(BunWeighing)
        for count, index in ((0, 2), (4, 1)):
            task.count = count
            with self.assertRaises(ValueError):
                next(task.run(None, index))
            self.assertEqual(task.count, count)

    def test_mass_alone_cannot_pass(self):
        task = BunWeighing.__new__(BunWeighing)
        xyz = np.zeros((4, 3))
        task.positions = lambda: xyz
        task.tray = xyz[:, :2].copy()
        # Columns represent the two jaws, pan and fixed base (including the tray).
        forces = np.zeros((4, 4))
        task.support = lambda: forces
        forces[:, 3] = 0.12
        task.check(0, 0.0)
        with self.assertRaises(RuntimeError):
            task.check(0, 50.0)
        forces[0, 3] = 0
        with self.assertRaises(RuntimeError):
            task.check(0, 0.0)
        for count, goal in enumerate(TARGETS, 1):
            forces[:] = 0
            forces[:count, 2] = 0.12
            forces[count:, 3] = 0.12
            task.check(count, goal)
            for bad in (goal - 0.26, goal + 0.3, np.nan):
                with self.assertRaises(RuntimeError):
                    task.check(count, bad)
            for col, load in enumerate((0.05, 0.05, 0, 0.05)):
                old = forces[0, col]
                forces[0, col] = load
                with self.assertRaises(RuntimeError):
                    task.check(count, goal)
                forces[0, col] = old
            if count < 4:
                xyz[-1, 0] = 0.14
                with self.assertRaises(RuntimeError):
                    task.check(count, goal)
                xyz[-1, 0] = 0
                forces[[0, -1]] = forces[[-1, 0]]
                with self.assertRaises(RuntimeError):
                    task.check(count, goal)


if __name__ == "__main__":
    unittest.main()
