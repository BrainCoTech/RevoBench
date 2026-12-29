"""Guard the passive hinges, full geometry, sequential brace and single-hand carry."""

import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from revobench.desk_glasses import (
    HZ,
    PARTS,
    verify_folding,
    verify_rest,
    verify_transfer,
)
from revobench.tabletop.safety import verify_motion

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


def world_meshes(stage, path):
    cache = UsdGeom.XformCache()
    result = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if prim.IsA(UsdGeom.Mesh):
            points = np.array(prim.GetAttribute("points").Get())
            matrix = np.array(cache.GetLocalToWorldTransform(prim))
            result[prim.GetName()] = points @ matrix[:3, :3] + matrix[3, :3]
    return result


class GlassesAssets(unittest.TestCase):
    def test_standalone_layers_and_mesh_alignment(self):
        visual = Usd.Stage.Open(str(ROOT / "scenes/desk_glasses.usda"))
        physics = Usd.Stage.Open(str(ROOT / "models/desk_glasses_physics.usdc"))
        layers = {Path(p.realPath).name for p in visual.GetUsedLayers() if p.realPath}
        self.assertEqual(
            layers,
            {
                "desk_glasses.usda",
                "desk_glasses.usdc",
                "glasses.usdc",
                "studio.usdc",
                "table.usdc",
                "revotron.usdc",
            },
        )
        self.assertFalse(physics.GetRootLayer().subLayerPaths)
        bodies = {
            "/glasses/" + name: "/World/Objects/object_0_glasses/Model/" + name
            for name in PARTS
        }
        for path, displayed in {**bodies, "/Case": "/World/Case"}.items():
            body = physics.GetPrimAtPath(path)
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(
                UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get()
            )
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            rendered = world_meshes(visual, displayed)
            collision = world_meshes(physics, path)
            self.assertEqual(rendered.keys(), collision.keys())
            self.assertTrue(rendered)
            for name, vertices in rendered.items():
                np.testing.assert_allclose(vertices, collision[name], atol=1e-7, rtol=0)

    def test_passive_hinges_without_position_springs(self):
        stage = Usd.Stage.Open(str(ROOT / "models/desk_glasses_physics.usdc"))
        joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
        self.assertEqual(len(joints), 2)
        for prim in joints:
            hinge = UsdPhysics.RevoluteJoint(prim)
            self.assertTrue(hinge)
            self.assertEqual(hinge.GetBody0Rel().GetTargets(), ["/glasses/body_8"])
            self.assertIn(hinge.GetBody1Rel().GetTargets()[0].name, PARTS[1:])
            self.assertEqual(
                hinge.GetUpperLimitAttr().Get() - hinge.GetLowerLimitAttr().Get(), 90
            )
            drive = UsdPhysics.DriveAPI(prim, "angular")
            self.assertEqual(drive.GetStiffnessAttr().Get(), 0)
            self.assertEqual(drive.GetTargetVelocityAttr().Get(), 0)
            self.assertGreater(drive.GetDampingAttr().Get(), 0)
            self.assertLess(prim.GetAttribute("physxJoint:jointFriction").Get(), 0.01)


class GlassesChecks(unittest.TestCase):
    def test_opposite_thumb_must_brace_each_fold_in_order(self):
        n = HZ // 2
        labels = np.repeat(["Inner", "Outer"], n)
        angles = np.zeros((2 * n, 2))
        angles[:n, 0] = np.linspace(1.5, 0, n)
        angles[:n, 1] = -1.5
        angles[n:, 1] = np.linspace(-1.5, 0, n)
        pads = np.zeros((2 * n, 2, 5, 3))
        pads[:n, 1, 0, 0] = pads[:n, 0, 1, 1] = 0.2
        pads[n:, 0, 0, 0] = pads[n:, 1, 2, 2] = 0.2
        self.assertEqual(
            verify_folding(labels, angles, pads)["braced_fold_steps"], [n, n]
        )
        for side in (0, 1):
            missing = pads.copy()
            missing[:, side, 0, 0] = 0
            with self.assertRaisesRegex(RuntimeError, "thumb support"):
                verify_folding(labels, angles, missing)
        angles[n - 1, 1] = 0
        with self.assertRaisesRegex(RuntimeError, "inner temple first"):
            verify_folding(labels, angles, pads)

    def transfer(self):
        labels = np.repeat(["Grip", "Lift", "Carry", "Lower", "Seat"], 8)
        n = len(labels)
        poses = np.zeros((n, 4, 7))
        angles = np.zeros((n, 2))
        pads = np.zeros((n, 2, 5, 3))
        pads[:, 1, 0, 0] = pads[:, 1, 1:4, 2] = 0.5
        desk = np.zeros((n, 3), bool)
        desk[:10, 0] = True
        clearance = np.full((n, 3), 0.055)
        clearance[:10, 0] = 0
        lining = (labels == "Seat").astype(float)
        return {
            "labels": labels,
            "poses": poses,
            "angles": angles,
            "pads": pads,
            "desk": desk,
            "proximity": desk.copy(),
            "lining": lining,
            "clearance": clearance,
        }

    def test_one_substep_on_desk_fails_for_each_body(self):
        data = self.transfer()
        # Non-loaded proximity during initial separation is expected.
        data["clearance"][10, 0] = 0.0001
        data["proximity"][10, 0] = True
        self.assertEqual(verify_transfer(**data)["carry_steps"], 8)
        for i in range(3):
            for step in (12, 17, 28):
                with self.subTest(body=PARTS[i], step=step):
                    data["desk"][step, i] = True
                    with self.assertRaisesRegex(RuntimeError, "table"):
                        verify_transfer(**data)
                    data["desk"][step, i] = False
                    data["proximity"][step, i] = True
                    with self.assertRaisesRegex(RuntimeError, "contact offset"):
                        verify_transfer(**data)
                    data["proximity"][step, i] = False
                    data["clearance"][step, i] = -0.0001
                    with self.assertRaisesRegex(RuntimeError, "clear"):
                        verify_transfer(**data)
                    data["clearance"][step, i] = 0.055

    def test_drag_lost_clamp_open_hinge_and_early_release(self):
        for key, index, value, error in [
            ("poses", (9, 0, 1), 0.01, "dragged"),
            ("pads", (20, 1, 0, 0), 0, "pressure"),
            ("pads", (20, 1, 2, 2), 0, "pressure"),
            ("angles", (21, 1), -0.2, "opened"),
            ("lining", 39, 0, "seating"),
        ]:
            with self.subTest(key=key, index=index):
                data = self.transfer()
                data[key][index] = value
                with self.assertRaisesRegex(RuntimeError, error):
                    verify_transfer(**data)

    def test_release_covers_all_parts_for_two_continuous_seconds(self):
        n = 2 * HZ
        poses = np.zeros((n, 4, 7))
        poses[:, :, 6] = 1
        poses[:, :3, 2] = 0.012
        angles = np.zeros((n, 2))
        touching = np.zeros(n, bool)
        lining = np.full(n, 0.4)
        vertices = [np.array([[-0.075, 0, -0.009], [0.075, 0, 0.009]])] * 3

        def check():
            return verify_rest(poses, angles, touching, lining, vertices)

        self.assertEqual(check()["released_seconds"], 2)
        for array, index, value, error in [
            (touching, 0, True, "Hand contact"),
            (lining, 123, 0, "support"),
            (poses, (219, 1, 0), 0.003, "moving"),
            (poses, (slice(None), 2, 0), 0.03, "outside"),
        ]:
            initial = array[index].copy()
            array[index] = value
            with self.assertRaisesRegex(RuntimeError, error):
                check()
            array[index] = initial

    def test_rigid_index_shell_budget_is_inclusive(self):
        name = "right_index_DIP_Link"
        pair = (name, "body_8", "rigid")
        verify_motion(1.07, {pair: 0.5}, {name})
        for depth in (0.500001, 0.726, 1.518):
            with self.assertRaisesRegex(RuntimeError, "Rigid penetration"):
                verify_motion(1.07, {pair: depth}, {name})
