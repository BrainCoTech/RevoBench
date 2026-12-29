"""Asset parity and negative controls for closing the expanding folio."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

KIT = ("carb", "omni", "omni.physx", "omni.physics", "omni.physx.bindings._physx")
with patch.dict(sys.modules, {name: MagicMock() for name in KIT}):
    from revobench.folder_store_pen import (
        EDGE,
        FolderStorePen,
        check_retention,
        pen_hull,
        stored_vertices,
    )
    from revobench.physics import BODY

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
BACK, COVER = "/root/E_body_1", "/root/E_envelope_2"
FOLDER = "/World/Objects/object_0_flat_folder/Model/"
PEN = "/World/Objects/object_1_insert_pen_pen/Model"
MODELS = {BACK: FOLDER + "E_body_1", COVER: FOLDER + "E_envelope_2", "/pen": PEN}


class FolderAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Usd.Stage.Open(str(ROOT / "scenes/folder_store_pen.usda"))
        cls.physics = Usd.Stage.Open(str(ROOT / "models/folder_store_pen_physics.usdc"))

    def test_floating_folder_with_one_passive_hinge(self):
        for stage in (self.scene, self.physics):
            self.assertFalse(stage.GetCompositionErrors())
        bodies = {
            str(p.GetPath()) for p in self.physics.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        self.assertEqual(bodies, {"/Table", *MODELS})
        for path in MODELS:
            body = self.physics.GetPrimAtPath(path)
            self.assertIs(body.GetAttribute("physics:rigidBodyEnabled").Get(), True)
            self.assertIs(body.GetAttribute("physics:kinematicEnabled").Get(), False)
            self.assertIs(body.GetAttribute("physxRigidBody:disableGravity").Get(), False)
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
        (joint,) = [p for p in self.physics.Traverse() if p.IsA(UsdPhysics.Joint)]
        self.assertTrue(joint.IsA(UsdPhysics.RevoluteJoint))
        self.assertEqual(
            [str(p) for p in joint.GetRelationship("physics:body0").GetTargets()], [BACK]
        )
        self.assertEqual(
            [str(p) for p in joint.GetRelationship("physics:body1").GetTargets()], [COVER]
        )
        for attr in ("stiffness", "targetPosition", "targetVelocity"):
            self.assertEqual(joint.GetAttribute("drive:angular:physics:" + attr).Get(), 0)
        self.assertEqual(FolderStorePen.actions, ("Lift Pen", "Open", "Store Pen", "Close"))

    def test_every_solid_is_drawn_and_collides(self):
        cache = UsdGeom.XformCache()
        for path, model in MODELS.items():
            rigid, visual = self.physics.GetPrimAtPath(path), self.scene.GetPrimAtPath(model)
            self.assertEqual(set(visual.GetChildrenNames()), set(rigid.GetChildrenNames()))
            for prim in rigid.GetChildren():
                with self.subTest(part=prim.GetPath()):
                    visible = visual.GetChild(prim.GetName())
                    self.assertEqual(UsdGeom.Imageable(visible).ComputeVisibility(), "inherited")
                    self.assertTrue(UsdShade.MaterialBindingAPI(visible).ComputeBoundMaterial()[0])
                    self.assertEqual(
                        cache.GetLocalToWorldTransform(prim),
                        cache.GetLocalToWorldTransform(visible),
                    )
                    for field in (
                        "points",
                        "faceVertexCounts",
                        "faceVertexIndices",
                        "subdivisionScheme",
                    ):
                        self.assertEqual(
                            prim.GetAttribute(field).Get(), visible.GetAttribute(field).Get()
                        )
                    self.assertTrue(prim.HasAPI(UsdPhysics.CollisionAPI))
                    self.assertTrue(prim.GetAttribute("physics:collisionEnabled").Get())
                    self.assertEqual(prim.GetAttribute("physics:approximation").Get(), "convexHull")
                    self.assertAlmostEqual(
                        prim.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                    )
                    self.assertEqual(prim.GetAttribute("physxCollision:restOffset").Get(), 0)
                    self.assertEqual(
                        prim.GetAttribute("physxConvexHullCollision:minThickness").Get(), 0
                    )
                    self.assertLess(len(prim.GetAttribute("points").Get()), 64)

    def test_opening_pose_separates_the_index_and_middle_knuckles(self):
        # This pose is maintained while the other hand stores the pen. Project
        # the complete knuckles onto palm Y, including their sensor backings.
        stage = Usd.Stage.Open(str(ROOT / "models/tabletop_revotron_physics.usdc"))
        root = stage.GetPrimAtPath(BODY)
        cache = UsdGeom.XformCache()

        def rotation(attr):
            q = attr.Get()
            return Rotation.from_quat([*q.GetImaginary(), q.GetReal()])

        def knuckle(finger, angles):
            r, p = Rotation.identity(), np.zeros(3)
            for part, angle in zip(("MPR", "MCP"), angles, strict=True):
                name = f"left_{finger}_{part}"
                joint = UsdPhysics.RevoluteJoint(root.GetChild("joints").GetChild(name + "_joint"))
                p += r.apply(joint.GetLocalPos0Attr().Get())
                # Both revolute axes are the joint frame's local X.
                turn = Rotation.from_rotvec([angle, 0, 0])
                r = (
                    r
                    * rotation(joint.GetLocalRot0Attr())
                    * turn
                    * rotation(joint.GetLocalRot1Attr()).inv()
                )
                p -= r.apply(joint.GetLocalPos1Attr().Get())
            link = root.GetChild(f"left_{finger}_MCP_Link")
            samples = []
            for mesh in Usd.PrimRange(link.GetChild("collisions")):
                if mesh.IsA(UsdGeom.Mesh):
                    frame = np.asarray(cache.ComputeRelativeTransform(mesh, link)[0])
                    points = np.asarray(mesh.GetAttribute("points").Get())
                    local = points @ frame[:3, :3] + frame[3, :3]
                    samples.extend(r.apply(local)[:, 1] + p[1])
            return samples

        index = knuckle("index", EDGE[12:14])
        middle = knuckle("middle", EDGE[16:18])
        self.assertLess(max(index), min(middle))

    def test_density_weighted_mass_and_inertia(self):
        for path, (minimum, maximum) in {
            BACK: (0.40, 0.55),
            COVER: (0.18, 0.25),
            "/pen": (0.02, 0.027),
        }.items():
            body = self.physics.GetPrimAtPath(path)
            api = UsdPhysics.MassAPI(body)
            center = np.array(api.GetCenterOfMassAttr().Get(), float)
            mass = api.GetMassAttr().Get()
            self.assertTrue(minimum < mass < maximum)
            first, tensor = np.zeros(3), np.zeros((3, 3))
            total = 0.0
            for prim in body.GetChildren():
                mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
                material = UsdPhysics.MaterialAPI(mat.GetPrim())
                self.assertLessEqual(material.GetStaticFrictionAttr().Get(), 0.95)
                self.assertLessEqual(material.GetDynamicFrictionAttr().Get(), 0.85)
                density = material.GetDensityAttr().Get()
                self.assertGreater(density, 0)
                if prim.GetName() in ("back_board", "bookcloth", "document", "lining"):
                    self.assertTrue(600 <= density <= 800)
                mesh = UsdGeom.Mesh(prim)
                vertices = np.asarray(mesh.GetPointsAttr().Get(), float)
                faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                m = np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation())
                solid = trimesh.Trimesh(vertices @ m[:3, :3] + m[3, :3], faces, process=False)
                self.assertTrue(solid.is_volume and solid.is_convex, prim.GetPath())
                solid.density = density
                total += solid.mass
                r = solid.center_mass - center
                first += solid.mass * r
                tensor += solid.moment_inertia + solid.mass * ((r @ r) * np.eye(3) - np.outer(r, r))
            self.assertAlmostEqual(total, mass, places=6)
            np.testing.assert_allclose(first / total, 0, atol=2e-8)
            axes = api.GetPrincipalAxesAttr().Get()
            rot = Rotation.from_quat([*axes.GetImaginary(), axes.GetReal()]).as_matrix()
            moment = np.array(api.GetDiagonalInertiaAttr().Get())
            self.assertTrue(np.all(moment > 0))
            np.testing.assert_allclose(rot @ np.diag(moment) @ rot.T, tensor, atol=1e-10, rtol=1e-5)


class Retention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Usd.Stage.Open(str(ROOT / "scenes/folder_store_pen.usda"))
        cls.vertices = pen_hull(stage.GetPrimAtPath(PEN))
        cls.base = np.array([0, 0.479, 0.8225, 0, 0, 0, 1])
        cls.pen = cls.base.copy()
        cls.pen[2] += 0.0095 - cls.vertices[:, 2].min()
        cls.inside = stored_vertices(cls.pen, cls.base, cls.vertices)

    def test_carried_by_the_back_board(self):
        yaw = Rotation.from_euler("z", 30, degrees=True)
        shift = np.array([0.010, -0.003, 0])

        def move(p):
            return np.r_[yaw.apply(p[:3]) + shift, yaw.as_quat()]

        moved = stored_vertices(move(self.pen), move(self.base), self.vertices)
        check_retention(moved, self.inside, 0, [0, 0.23], settled=True)

    def test_center_inside_but_either_end_protrudes(self):
        for y in (-0.032, 0.032):
            pen = self.pen.copy()
            pen[1] += y
            pen[3:] = Rotation.from_euler("z", 90, degrees=True).as_quat()
            points = stored_vertices(pen, self.base, self.vertices)
            with self.assertRaisesRegex(RuntimeError, "outside"):
                check_retention(points, None, 0, [0, 0.23], settled=True)

    def test_tilted_tip_through_the_liner(self):
        pen = self.pen.copy()
        pen[3:] = Rotation.from_euler("y", -27, degrees=True).as_quat()
        points = stored_vertices(pen, self.base, self.vertices)
        points[:, 2] += 0.0095 - points[:, 2].min()
        with self.assertRaisesRegex(RuntimeError, "outside"):
            check_retention(points, None, 0, [0, 0.23], settled=True)

    def test_transient_scrape_or_shift_during_closure(self):
        with self.assertRaisesRegex(RuntimeError, "brushed"):
            check_retention(self.inside, self.inside, 0, [0.01, 0.23], settled=False)
        with self.assertRaisesRegex(RuntimeError, "shifted"):
            check_retention(self.inside + [0.002, 0, 0], self.inside, 0, [0, 0.23], settled=False)

    def test_no_resting_credit_for_floating_or_rolling_pen(self):
        with self.assertRaisesRegex(RuntimeError, "at rest"):
            check_retention(self.inside, self.inside, 0.04, [0, 0.23], settled=True)
        for settled in (False, True):
            with self.assertRaisesRegex(RuntimeError, "not supported"):
                check_retention(self.inside, self.inside, 0, [0, 0], settled=settled)

    def test_rotating_in_place_moves_the_tips(self):
        pen = self.pen.copy()
        pen[3:] = Rotation.from_euler("z", 2, degrees=True).as_quat()
        points = stored_vertices(pen, self.base, self.vertices)
        with self.assertRaisesRegex(RuntimeError, "shifted"):
            check_retention(points, self.inside, 0, [0, 0.23], settled=False)


if __name__ == "__main__":
    unittest.main()
