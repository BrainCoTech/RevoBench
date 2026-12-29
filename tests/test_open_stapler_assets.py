"""Offline checks for the free stapler, its loading bay and the collated refill."""

import unittest
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
BASE = "/stapler/E_body_2"
MAG = "/stapler/E_stapler_needle_3"
COVER = "/stapler/E_shell_1"
STRIP = "/staple_strip"
MASSES = {BASE: 0.150, MAG: 0.028, COVER: 0.061, STRIP: 0.0158}
MODEL = "/World/Objects/stapler/Model"


def local_mesh(prim):
    """Read mesh in its link frame, in millimetres."""
    v = np.asarray(prim.GetAttribute("points").Get(), dtype=float)
    f = np.asarray(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
    xf = np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation())
    return trimesh.Trimesh(1000 * (v @ xf[:3, :3] + xf[3, :3]), f, process=False)


class StaplerAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Usd.Stage.Open(str(ROOT / "scenes/open_stapler.usda"))
        cls.sim = Usd.Stage.Open(str(ROOT / "models/open_stapler_physics.usdc"))
        cls.parts = {
            path: {p.GetName(): local_mesh(p) for p in cls.sim.GetPrimAtPath(path).GetChildren()}
            for path in MASSES
        }

    def test_scene_and_free_bodies(self):
        files = {Path(layer.identifier).name for layer in self.scene.GetUsedLayers()}
        self.assertIn("open_stapler.usdc", files)
        self.assertNotIn("stapler.usdc", files)
        for stage in (self.scene, self.sim):
            self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1)
            self.assertEqual(UsdGeom.GetStageUpAxis(stage), "Z")
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
        bed = cache.ComputeWorldBound(self.sim.GetPrimAtPath("/stapler")).ComputeAlignedRange()
        strip = cache.ComputeWorldBound(self.sim.GetPrimAtPath(STRIP)).ComputeAlignedRange()
        desk = cache.ComputeWorldBound(self.sim.GetPrimAtPath("/Table")).ComputeAlignedRange()
        np.testing.assert_allclose(np.array(bed.GetSize()) * 1000, [154, 39, 56.2], atol=1e-5)
        self.assertLess(strip.GetMax()[1], bed.GetMin()[1])
        for bounds in (bed, strip):
            self.assertAlmostEqual(bounds.GetMin()[2] - desk.GetMax()[2], 0.00015)
        bodies = {
            str(p.GetPath()) for p in self.sim.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        self.assertEqual(bodies, set(MASSES) | {"/Table"})
        for path, kg in MASSES.items():
            p = self.sim.GetPrimAtPath(path)
            self.assertTrue(p.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertIs(p.GetAttribute("physics:kinematicEnabled").Get(), False)
            self.assertIs(p.GetAttribute("physxRigidBody:disableGravity").Get(), False)
            self.assertEqual(p.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(p.GetAttribute("physxContactReport:threshold").Get(), 0)
            mass = UsdPhysics.MassAPI(p)
            self.assertAlmostEqual(mass.GetMassAttr().Get(), kg)
            solid = trimesh.util.concatenate(list(self.parts[path].values()))
            props = solid.mass_properties
            np.testing.assert_allclose(
                mass.GetCenterOfMassAttr().Get(), props.center_mass * 1e-3, atol=1e-8
            )
            q = mass.GetPrincipalAxesAttr().Get()
            axes = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
            moments = np.asarray(mass.GetDiagonalInertiaAttr().Get())
            self.assertTrue(np.all(moments > 0))
            np.testing.assert_allclose(
                axes @ np.diag(moments) @ axes.T,
                props.inertia * (kg * 1e-6 / props.mass),
                atol=1e-10,
                rtol=1e-5,
            )

    def test_only_passive_hinge_and_internal_magazine_mount(self):
        root = self.sim.GetPrimAtPath(BASE)
        self.assertTrue(root.HasAPI(UsdPhysics.ArticulationRootAPI))
        self.assertEqual(root.GetAttribute("physxArticulation:sleepThreshold").Get(), 0)
        self.assertTrue(root.GetAttribute("physxArticulation:enabledSelfCollisions").Get())
        joints = [p for p in self.sim.Traverse() if p.IsA(UsdPhysics.Joint)]
        self.assertEqual(len(joints), 2)
        for joint_type, child in ((UsdPhysics.FixedJoint, MAG), (UsdPhysics.RevoluteJoint, COVER)):
            (joint,) = [joint_type(p) for p in joints if p.IsA(joint_type)]
            self.assertEqual(joint.GetBody0Rel().GetTargets(), [BASE])
            self.assertEqual(joint.GetBody1Rel().GetTargets(), [child])
        hinge = UsdPhysics.RevoluteJoint.Get(self.sim, "/stapler/RevoluteJoint_stapler_1_up")
        self.assertEqual(hinge.GetAxisAttr().Get(), "Y")
        self.assertEqual(
            (hinge.GetLowerLimitAttr().Get(), hinge.GetUpperLimitAttr().Get()), (-116, 0)
        )
        np.testing.assert_allclose(hinge.GetLocalPos0Attr().Get(), [-0.061, 0, 0.035])
        np.testing.assert_array_equal(hinge.GetLocalPos1Attr().Get(), [0, 0, 0])
        drive = UsdPhysics.DriveAPI(hinge.GetPrim(), "angular")
        self.assertEqual(drive.GetStiffnessAttr().Get(), 0)
        self.assertEqual(drive.GetTargetPositionAttr().Get(), 0)
        self.assertEqual(drive.GetTargetVelocityAttr().Get(), 0)
        self.assertGreater(drive.GetDampingAttr().Get(), 0)
        self.assertGreater(hinge.GetPrim().GetAttribute("physxJoint:jointFriction").Get(), 0)

    def test_visual_mesh_is_the_contact_hull(self):
        cache = UsdGeom.XformCache()
        for path in MASSES:
            body = self.sim.GetPrimAtPath(path)
            display = self.scene.GetPrimAtPath(
                "/World" + STRIP if path == STRIP else MODEL + "/" + body.GetName()
            )
            self.assertEqual(display.GetChildrenNames(), body.GetChildrenNames())
            for p in body.GetChildren():
                v = display.GetChild(p.GetName())
                self.assertTrue(v.IsA(UsdGeom.Mesh) and p.IsA(UsdGeom.Mesh))
                self.assertEqual(UsdGeom.Imageable(v).ComputeVisibility(), "inherited")
                self.assertEqual(UsdGeom.Imageable(v).ComputePurpose(), "default")
                self.assertTrue(UsdShade.MaterialBindingAPI(v).ComputeBoundMaterial()[0])
                self.assertTrue(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get())
                self.assertEqual(
                    UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get(), "convexHull"
                )
                self.assertAlmostEqual(
                    p.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(p.GetAttribute("physxCollision:restOffset").Get(), 0)
                for key in ("points", "faceVertexCounts", "faceVertexIndices", "subdivisionScheme"):
                    self.assertEqual(
                        v.GetAttribute(key).Get(), p.GetAttribute(key).Get(), p.GetPath()
                    )
                self.assertEqual(
                    cache.GetLocalToWorldTransform(v), cache.GetLocalToWorldTransform(p)
                )
                solid = self.parts[path][p.GetName()]
                self.assertTrue(solid.is_volume and solid.is_convex, p.GetPath())
                surface = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0]
                mat = UsdPhysics.MaterialAPI(surface.GetPrim())
                self.assertEqual(mat.GetRestitutionAttr().Get(), 0)
                if path == STRIP or p.GetName() == "sole":
                    expected = (0.50, 0.42) if path == STRIP else (0.95, 0.85)
                    np.testing.assert_allclose(
                        [mat.GetStaticFrictionAttr().Get(), mat.GetDynamicFrictionAttr().Get()],
                        expected,
                    )

    def test_refill_and_channel_clearances(self):
        strip, mag = self.parts[STRIP], self.parts[MAG]
        self.assertEqual(len(strip), 3 * 60)
        wires = trimesh.util.concatenate(list(strip.values()))
        np.testing.assert_allclose(wires.extents, [60, 12.8, 7.6], atol=1e-5)
        opening = strip["far_00"].bounds[0, 1] - strip["near_00"].bounds[1, 1]
        self.assertGreater(opening, mag["guide"].extents[1])
        for side, sign in (("near", -1), ("far", 1)):
            for section in ("upper", "lower", "rear", "front"):
                wall = mag[f"wall_{side}_{section}"]
                edge = (sign * wall.vertices[:, 1]).min()
                self.assertAlmostEqual(edge - wires.extents[1] / 2, 0.6, places=5)
        start, end = mag["follower"].bounds[1, 0], mag["front_stop"].bounds[0, 0]
        self.assertAlmostEqual(end - start - wires.extents[0], 5.6, places=5)
        self.assertGreater(len([k for k in mag if k.startswith("spring_")]), 1)
        floor = mag["floor"].bounds[1, 2]
        self.assertAlmostEqual(floor, 21.8, places=5)
        self.assertLess(mag["guide"].bounds[1, 2], floor + strip["crown_00"].bounds[0, 2])
        self.assertGreater(mag["wall_far_upper"].bounds[1, 2], floor + wires.extents[2])

    def test_channel_accepts_refill_and_both_walls_stop_it(self):
        rail = trimesh.collision.CollisionManager()
        for name, part in self.parts[MAG].items():
            rail.add_object(name, part)
        wires = trimesh.util.concatenate(list(self.parts[STRIP].values()))
        pose = np.eye(4)
        for z in np.linspace(32.9, 21.801, 24):
            pose[:3, 3] = [31.2, 0, z]
            self.assertFalse(rail.in_collision_single(wires, pose), z)
        for sign, side in ((-1, "near"), (1, "far")):
            pose[1, 3] = sign * 0.59
            self.assertFalse(rail.in_collision_single(wires, pose))
            pose[1, 3] = sign * 0.61
            collision, names = rail.in_collision_single(wires, pose, return_names=True)
            self.assertTrue(collision)
            self.assertTrue(all(name.startswith("wall_" + side) for name in names))

    def test_loaded_cover_sweep(self):
        # Check the full travel, including adjacent links that PhysX may filter.
        stationary = trimesh.collision.CollisionManager()
        for path in (BASE, MAG, STRIP):
            transform = np.eye(4)
            if path == STRIP:
                transform[:3, 3] = [31.2, 0, 21.8]
            for key, part in self.parts[path].items():
                stationary.add_object(path + "/" + key, part, transform)
        lid = trimesh.util.concatenate(list(self.parts[COVER].values()))
        pivot = self.sim.GetPrimAtPath(COVER).GetAttribute("xformOp:translate").Get()
        transform = np.eye(4)
        transform[:3, 3] = np.asarray(pivot) * 1000
        for degrees in range(117):
            transform[:3, :3] = Rotation.from_euler("y", -degrees, degrees=True).as_matrix()
            self.assertFalse(stationary.in_collision_single(lid, transform), degrees)
