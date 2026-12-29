"""Check the bakery mechanism and reject false transfers without launching Kit."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

with patch.dict(
    sys.modules,
    {
        name: MagicMock()
        for name in ("revobench.physics", "revobench.pipette", "scipy.spatial.transform")
    },
):
    from revobench.bakery_tongs import BakeryTongs

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


class Bakery(unittest.TestCase):
    def test_only_one_spring_between_free_arms(self):
        sim = Usd.Stage.Open(str(ROOT / "models/bakery_tongs_physics.usdc"))
        scene = Usd.Stage.Open(str(ROOT / "scenes/bakery_tongs.usda"))
        moving = {
            "/Tongs/palm": "palm_arm",
            "/Tongs/fingers": "fingers_arm",
            "/loaf_1": "loaf_1",
            "/loaf_2": "loaf_2",
        }
        for path, name in moving.items():
            body = sim.GetPrimAtPath(path)
            visual = scene.GetPrimAtPath("/World/Objects/" + name)
            self.assertEqual(
                body.GetAttribute("xformOp:translate").Get(),
                visual.GetAttribute("xformOp:translate").Get(),
            )
            np.testing.assert_array_equal(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(visual).GetLocalTransformation(),
            )
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())
            if path.startswith("/loaf"):
                self.assertAlmostEqual(UsdPhysics.MassAPI(body).GetMassAttr().Get(), 0.038)
                self.assertTrue(body.GetChild("roll").HasAPI(UsdPhysics.CollisionAPI))
            else:
                self.assertTrue(
                    sim.GetPrimAtPath(path + "/grip/inlay").HasAPI(UsdPhysics.CollisionAPI)
                )
                self.assertTrue(body.GetChild("toe").HasAPI(UsdPhysics.CollisionAPI))
        joints = [p for p in sim.Traverse() if p.IsA(UsdPhysics.Joint)]
        self.assertEqual(len(joints), 1)
        self.assertTrue(joints[0].IsA(UsdPhysics.RevoluteJoint))
        hinge = UsdPhysics.RevoluteJoint(joints[0])
        self.assertEqual(hinge.GetBody0Rel().GetTargets(), ["/Tongs/palm"])
        self.assertEqual(hinge.GetBody1Rel().GetTargets(), ["/Tongs/fingers"])
        self.assertLess(hinge.GetLowerLimitAttr().Get(), 0)
        self.assertEqual(hinge.GetUpperLimitAttr().Get(), 0)
        spring = UsdPhysics.DriveAPI(joints[0], "angular")
        self.assertGreater(spring.GetTargetPositionAttr().Get(), 0)
        self.assertGreater(spring.GetStiffnessAttr().Get(), 0)
        self.assertGreater(spring.GetDampingAttr().Get(), 0)

    def test_scored_rolls_have_separate_matte_crusts(self):
        scene = Usd.Stage.Open(str(ROOT / "scenes/bakery_tongs.usda"))
        textures = set()
        for loaf in ("loaf_1", "loaf_2"):
            mesh = scene.GetPrimAtPath(f"/World/Objects/{loaf}/crust")
            mat = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
            surface = mat.ComputeSurfaceSource()[0]
            self.assertGreater(surface.GetInput("roughness").Get(), 0.65)
            texture = surface.GetInput("diffuseColor").GetConnectedSource()[0]
            file = texture.GetInput("file").Get().resolvedPath
            self.assertTrue(Path(file).is_file())
            textures.add(file)
            uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
            self.assertEqual(uv.GetInterpolation(), "vertex")
            self.assertEqual(len(uv.Get()), len(mesh.GetAttribute("points").Get()))
        self.assertEqual(len(textures), 2)

    def test_thumb_and_fingers_must_oppose(self):
        task = BakeryTongs.__new__(BakeryTongs)
        task.thumb, task.digits = [1], [2, 3]
        task.load = MagicMock(return_value=np.array([[3.0, 0, 0, 0], [0, 0, 1.0, 0]]))
        self.assertFalse(task.opposed())
        task.load.return_value[0, 1] = 0.3
        self.assertTrue(task.opposed())
        task.load.return_value[1, 2] = 0
        self.assertFalse(task.opposed())

    def test_tray_support_is_individual(self):
        task = BakeryTongs.__new__(BakeryTongs)
        task.slots = np.array([[0.096, 0.458, 0.844], [0.096, 0.592, 0.844]])
        task.ids = [0, 1]
        task.loaves = MagicMock()
        poses = np.array([[-0.109, 0.458, 0.841, 0, 0, 0, 1], [-0.109, 0.592, 0.841, 0, 0, 0, 1]])
        task.loaves.get_transforms.return_value = poses
        task.loaves.get_velocities.return_value = np.zeros((2, 6))
        forces = np.array([[0, 0, 0, 0.373], [0, 0, 0, 0.373]])
        task.supports = MagicMock(return_value=forces)
        task.check(2)
        for row in ([0, 0, 0, 0], [0.2, 0.2, 0, 0.373], [0, 0, 0.373, 0], [0, 0, 0, 0.746]):
            forces[0] = row
            with self.assertRaises(RuntimeError):
                task.check(2)
        forces[0] = forces[1]
        poses[0, :3] = poses[1, :3]
        with self.assertRaises(RuntimeError):
            task.check(2)
