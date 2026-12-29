"""Check the assembly_v1 mechanics and the matching viewer without starting Kit."""

import math
import unittest
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
# Mass (kg), initial translation (m), yaw (degrees), number of physical shapes.
PARTS = {
    "fixture": (3.0, (0, 0.56, 0.8225), 0, 369),
    "nut": (0.072, (-0.213, 0.472, 0.8347), 0, 150),
    "gear60": (0.160, (-0.076, 0.622, 0.8347), 3, 92),
    "gear40": (0.085, (0.024, 0.472, 0.8347), 0, 72),
    "gear20": (0.028, (0.084, 0.622, 0.8347), 9, 52),
    "plug": (0.042, (0.205, 0.472, 0.8345), 0, 3),
}


class AssemblyAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = Usd.Stage.Open(str(ROOT / "models/assembly_bench_physics.usdc"))
        cls.view = Usd.Stage.Open(str(ROOT / "scenes/assembly_bench.usda"))
        cls.cache = UsdGeom.XformCache()

    def world(self, prim):
        return self.cache.GetLocalToWorldTransform(prim)

    def test_only_fixture_is_anchored(self):
        joints = [p for p in self.sim.Traverse() if p.IsA(UsdPhysics.Joint)]
        self.assertEqual([str(p.GetPath()) for p in joints], ["/fixture/mount"])
        mount = UsdPhysics.FixedJoint(joints[0])
        self.assertFalse(mount.GetBody0Rel().GetTargets())
        self.assertEqual(mount.GetBody1Rel().GetTargets(), ["/fixture"])
        self.assertTrue(
            Gf.IsClose(
                mount.GetLocalPos0Attr().Get(), Gf.Vec3f(*PARTS["fixture"][1]), 1e-7
            )
        )
        self.assertEqual(mount.GetLocalPos1Attr().Get(), Gf.Vec3f(0))
        rigid_bodies = {
            str(p.GetPath())
            for p in self.sim.Traverse()
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        self.assertEqual(rigid_bodies, {"/Table"} | {"/" + name for name in PARTS})
        for name, (mass, xyz, yaw, _) in PARTS.items():
            with self.subTest(name=name):
                body = self.sim.GetPrimAtPath("/" + name)
                rigid = UsdPhysics.RigidBodyAPI(body)
                self.assertTrue(rigid.GetRigidBodyEnabledAttr().Get())
                self.assertFalse(rigid.GetKinematicEnabledAttr().Get())
                self.assertAlmostEqual(
                    UsdPhysics.MassAPI(body).GetMassAttr().Get(), mass
                )
                self.assertFalse(UsdGeom.Xformable(body).TransformMightBeTimeVarying())
                expected = Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), yaw))
                expected.SetTranslateOnly(Gf.Vec3d(*xyz))
                # USD stores the gear orientations as single-precision quaternions.
                self.assertTrue(Gf.IsClose(self.world(body), expected, 1e-6))

    def test_table_and_each_collider_match_the_display(self):
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        for stage, path in [(self.sim, "/Table"), (self.view, "/World/Table")]:
            box = bounds.ComputeWorldBound(
                stage.GetPrimAtPath(path)
            ).ComputeAlignedRange()
            self.assertAlmostEqual(box.GetMax()[2], 0.8225)
        for name, (_, _, _, count) in PARTS.items():
            body = self.sim.GetPrimAtPath("/" + name)
            display = self.view.GetPrimAtPath("/World/Objects/" + name)
            self.assertEqual(self.world(body), self.world(display))
            shapes = [
                p for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI)
            ]
            self.assertEqual(len(shapes), count, name)
            for shape in shapes:
                twin = display.GetChild(shape.GetName())
                self.assertEqual(shape.GetTypeName(), twin.GetTypeName())
                self.assertEqual(self.world(shape), self.world(twin))
                if shape.IsA(UsdGeom.Mesh):
                    keys = ("points", "faceVertexCounts", "faceVertexIndices", "subdivisionScheme")
                    hull = UsdPhysics.MeshCollisionAPI(shape)
                    self.assertEqual(hull.GetApproximationAttr().Get(), "convexHull")
                elif shape.IsA(UsdGeom.Cube):
                    keys = ("size",)
                else:
                    keys = ("radius", "height", "axis")
                for key in keys:
                    self.assertEqual(
                        shape.GetAttribute(key).Get(), twin.GetAttribute(key).Get()
                    )
                self.assertTrue(
                    UsdPhysics.CollisionAPI(shape).GetCollisionEnabledAttr().Get()
                )
                self.assertFalse(twin.HasAPI(UsdPhysics.CollisionAPI))
                self.assertAlmostEqual(
                    shape.GetAttribute("physxCollision:contactOffset").Get(), 0.0001
                )
                self.assertEqual(
                    shape.GetAttribute("physxCollision:restOffset").Get(), 0
                )
                material, _ = UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial(
                    "physics"
                )
                surface = UsdPhysics.MaterialAPI(material.GetPrim())
                self.assertEqual(surface.GetStaticFrictionAttr().Get(), 1)
                self.assertEqual(surface.GetDynamicFrictionAttr().Get(), 1)

    def test_machined_surfaces_keep_texture_coordinates_and_packaged_grain(self):
        for name in ("fixture/GearBed", "fixture/NutBed", "gear40/web_1", "plug/grip_3"):
            with self.subTest(name=name):
                part = self.view.GetPrimAtPath("/World/Objects/" + name)
                uv = UsdGeom.PrimvarsAPI(part).GetPrimvar("st").Get()
                self.assertEqual(len(uv), len(UsdGeom.Mesh(part).GetPointsAttr().Get()))
                material, _ = UsdShade.MaterialBindingAPI(part).ComputeBoundMaterial()
                tex = material.GetPrim().GetChild("Grain")
                asset = tex.GetAttribute("inputs:file").Get()
                self.assertEqual(asset.path, "../textures/assembly_bench.png")
                self.assertTrue(asset.resolvedPath)

    def test_mating_threads_are_right_handed_with_four_mm_lead(self):
        for name, turns, origin, radius in [
            ("fixture", 12, (-0.213, 0.062, 0.014), 0.01465),
            ("nut", 5, (0, 0, 0.001), 0.0157),
        ]:
            body = self.sim.GetPrimAtPath("/" + name)
            pieces = [
                p for p in body.GetChildren() if p.GetName().startswith("thread_")
            ]
            self.assertEqual(len(pieces), 24 * turns)
            for i, part in enumerate(pieces):
                theta = i * math.tau / 24
                expected = Gf.Vec3d(*origin) + Gf.Vec3d(
                    radius * math.cos(theta), radius * math.sin(theta), i * 0.004 / 24
                )
                self.assertTrue(part.HasAPI(UsdPhysics.CollisionAPI))
                self.assertTrue(
                    Gf.IsClose(
                        part.GetAttribute("xformOp:translate").Get(), expected, 1e-8
                    )
                )

    def test_open_bores_individual_teeth_and_keyed_plug(self):
        for n in (60, 40, 20):
            gear = self.sim.GetPrimAtPath(f"/gear{n}")
            teeth = [p for p in gear.GetChildren() if p.GetName().startswith("tooth_")]
            self.assertEqual(len(teeth), n)
            for part in gear.GetChildren():
                self.assertTrue(part.HasAPI(UsdPhysics.CollisionAPI))
                x, y, _ = part.GetAttribute("xformOp:translate").Get()
                half_width = part.GetAttribute("xformOp:scale").Get()[0] / 2
                self.assertGreaterEqual(math.hypot(x, y) - half_width, 0.0068 - 1e-8)
        plug = self.sim.GetPrimAtPath("/plug")
        self.assertEqual(
            {p.GetName() for p in plug.GetChildren()}, {"nose_1", "key_2", "grip_3"}
        )


if __name__ == "__main__":
    unittest.main()
