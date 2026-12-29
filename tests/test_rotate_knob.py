"""Check the rotary panel, spring and controller without starting Kit."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from revobench.knob import Knob

ASSETS = Path(__file__).resolve().parents[1] / "src/revobench"
SCENE = ASSETS / "scenes/rotate_knob.usda"
ROTOR = "/World/Objects/knob/Model/link_0"


class RotaryPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.physics = Usd.Stage.Open(str(ASSETS / "models/rotate_knob_physics.usdc"))
        cls.scene = Usd.Stage.Open(str(SCENE))

    def test_shared_convex_solids(self):
        objects = self.scene.GetPrimAtPath("/World/Objects")
        self.assertEqual(objects.GetChildrenNames(), ["knob_board", "knob"])
        cache = UsdGeom.XformCache()
        for name, path in [("knob_board", "/World/Objects/knob_board/Model"), ("link_0", ROTOR)]:
            body = self.physics.GetPrimAtPath("/knob/" + name)
            rigid = UsdPhysics.RigidBodyAPI(body)
            self.assertTrue(rigid.GetRigidBodyEnabledAttr().Get())
            self.assertFalse(rigid.GetKinematicEnabledAttr().Get())
            self.assertEqual(body.GetAttribute("physxRigidBody:disableGravity").Get(), False)
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertGreater(UsdPhysics.MassAPI(body).GetMassAttr().Get(), 0)
            parts = {
                p.GetName(): p for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI)
            }
            display = self.scene.GetPrimAtPath(path)
            meshes = {p.GetName(): p for p in Usd.PrimRange(display) if p.IsA(UsdGeom.Gprim)}
            self.assertTrue(parts)
            self.assertEqual(meshes.keys(), parts.keys())
            for key, shape in parts.items():
                with self.subTest(part=key):
                    visual = meshes[key]
                    self.assertEqual(UsdGeom.Imageable(visual).ComputeVisibility(), "inherited")
                    self.assertTrue(UsdPhysics.CollisionAPI(shape).GetCollisionEnabledAttr().Get())
                    self.assertEqual(
                        UsdPhysics.MeshCollisionAPI(shape).GetApproximationAttr().Get(),
                        "convexHull",
                    )
                    self.assertAlmostEqual(
                        shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                    )
                    self.assertEqual(shape.GetAttribute("physxCollision:restOffset").Get(), 0)
                    self.assertEqual(
                        cache.GetLocalToWorldTransform(visual),
                        cache.GetLocalToWorldTransform(shape),
                    )
                    for attr in ("points", "faceVertexIndices", "faceVertexCounts"):
                        self.assertEqual(
                            visual.GetAttribute(attr).Get(), shape.GetAttribute(attr).Get()
                        )
                    # The hull must not fill any concavities in the display mesh.
                    xyz = np.array(shape.GetAttribute("points").Get(), dtype=float)
                    faces = np.array(shape.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
                    a, b, c = (xyz - xyz.mean(0))[faces].transpose(1, 0, 2)
                    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
                    self.assertAlmostEqual(volume / ConvexHull(xyz).volume, 1, places=5)

    def test_grip_and_index(self):
        grip = self.physics.GetPrimAtPath("/knob/link_0/Knurl")
        mat, _ = UsdShade.MaterialBindingAPI(grip).ComputeBoundMaterial("physics")
        friction = UsdPhysics.MaterialAPI(mat.GetPrim())
        self.assertAlmostEqual(friction.GetStaticFrictionAttr().Get(), 0.90)
        self.assertAlmostEqual(friction.GetDynamicFrictionAttr().Get(), 0.80)
        self.assertEqual(friction.GetRestitutionAttr().Get(), 0)
        stage = Usd.Stage.Open(str(SCENE))
        link = stage.GetPrimAtPath(ROTOR)
        plate = stage.GetPrimAtPath("/World/Objects/knob_board/Model")
        pivot = UsdGeom.Xformable(link).GetLocalTransformation().ExtractTranslation()
        task = Knob.__new__(Knob)
        task.link = 0
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            task.transform = UsdGeom.Xformable(link).MakeMatrixXform()
            for degrees in (0, Knob.target_deg, 0):
                turn = Rotation.from_euler("x", -degrees, degrees=True)
                pose = np.r_[pivot, turn.as_quat()]
                task.unit = SimpleNamespace(get_link_transforms=lambda p=pose: p[None, None])
                task.show()
                cache = UsdGeom.XformCache()
                for name in ("Cap", "Pointer"):
                    part = link.GetChild(name)
                    self.assertTrue(part.GetAttribute("primvars:st").Get())
                    world = cache.GetLocalToWorldTransform(part)
                    np.testing.assert_allclose(
                        world.TransformDir((0, 0, 1000)), turn.apply([0, 0, 1]), atol=1e-7
                    )
                    np.testing.assert_allclose(world.ExtractTranslation(), pivot, atol=1e-7)
                np.testing.assert_allclose(
                    cache.GetLocalToWorldTransform(plate).TransformDir((0, 0, 1)), [0, 0, 1]
                )

    def test_neutral_torsion_spring(self):
        root = self.physics.GetPrimAtPath("/knob/root_joint")
        self.assertEqual(root.GetAttribute("physxArticulation:sleepThreshold").Get(), 0)
        self.assertEqual(
            UsdPhysics.FixedJoint(root).GetBody1Rel().GetTargets(), ["/knob/knob_board"]
        )
        joint = UsdPhysics.RevoluteJoint.Get(self.physics, "/knob/joints/joint_0")
        self.assertEqual(joint.GetBody0Rel().GetTargets(), ["/knob/knob_board"])
        self.assertEqual(joint.GetBody1Rel().GetTargets(), ["/knob/link_0"])
        self.assertEqual(joint.GetAxisAttr().Get(), "X")
        for rotation in (joint.GetLocalRot0Attr(), joint.GetLocalRot1Attr()):
            np.testing.assert_allclose(rotation.Get().Transform((1, 0, 0)), [-1, 0, 0])
        self.assertEqual(
            (joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()), (-90, 90)
        )
        drive = UsdPhysics.DriveAPI.Get(joint.GetPrim(), "angular")
        self.assertEqual(drive.GetTypeAttr().Get(), "force")
        for attr in (drive.GetTargetPositionAttr(), drive.GetTargetVelocityAttr()):
            self.assertEqual(attr.Get(), 0)
            self.assertFalse(attr.ValueMightBeTimeVarying())
        stiffness = np.degrees(drive.GetStiffnessAttr().Get())
        damping = np.degrees(drive.GetDampingAttr().Get())
        self.assertAlmostEqual(stiffness, 0.055)
        self.assertAlmostEqual(damping, 0.013)
        self.assertGreater(drive.GetMaxForceAttr().Get(), stiffness * np.pi / 2)
        mass = UsdPhysics.MassAPI(self.physics.GetPrimAtPath("/knob/link_0"))
        inertia = mass.GetDiagonalInertiaAttr().Get()[0]
        # An overdamped free release should settle without crossing zero.
        self.assertGreater(inertia, 0)
        self.assertGreater(damping**2, 4 * inertia * stiffness)


class TurnChecks(unittest.TestCase):
    def exercise(self, *, target=35, angle=35, returned=0, grip=1, released=0, slip=False):
        """Feed the control loop specific sensor readings to exercise its failure paths."""
        sim = SimpleNamespace(home=np.zeros((2, 28)), phase="")
        task = Knob.__new__(Knob)
        task.pivot = np.zeros(3)
        task.target_deg = target
        sim.palms = lambda q: np.eye(4)[None]
        sim.shift = lambda q, *args: q.copy()

        def step(q, label):
            sim.target, sim.phase = q, label
            return label

        def read_angle():
            if sim.phase == "Grasping":
                return 0
            return np.radians(returned if sim.phase == "Checking return" else angle)

        def read_loads():
            values = np.full(5, released if sim.phase == "Checking return" else grip)
            if slip and sim.phase in ("Turning", "Holding"):
                values[0] = 0
            return values

        sim.step = step
        sim.move = lambda q, ticks, label: (step(q, label) for _ in range(ticks))
        task.angle = read_angle
        task.loads = read_loads
        return list(task.run(sim, 0))

    def test_hold_then_release_and_return(self):
        for target in (30, 35):
            with self.subTest(target=target):
                labels = self.exercise(target=target, angle=target)
                self.assertLess(labels.index("Turning"), labels.index("Holding"))
                self.assertGreaterEqual(labels.count("Holding"), 45)
                self.assertLess(labels.index("Holding"), labels.index("Releasing"))
                self.assertEqual(labels[-60:], ["Checking return"] * 60)

    def test_reject_missed_turn_overshoot_and_incomplete_release(self):
        for values, reason in [
            ({"grip": 0}, "Grip missed"),
            ({"slip": True}, "Grip slipped"),
            ({"angle": 32}, "Turn missed"),
            ({"angle": 36}, "overshot"),
            ({"returned": 1}, "Spring return"),
            ({"released": 0.1}, "Spring return"),
        ]:
            with self.subTest(values=values), self.assertRaisesRegex(RuntimeError, reason):
                self.exercise(**values)


if __name__ == "__main__":
    unittest.main()
