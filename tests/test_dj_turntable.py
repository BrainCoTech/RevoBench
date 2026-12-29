"""Offline passive-console checks and adversarial beat evidence."""

import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull

from revobench.turntable import (
    DRAG,
    HALF,
    HZ,
    INTRO,
    PADS,
    SEQUENCE,
    Turntable,
    verify_set,
)

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
INERTIA = 0.00275


def fixture():
    """A synthetic triangle-tipped speed profile, for the verifier only."""
    samples = np.zeros((5792, 13))
    samples[:, 1:5] = -0.00056
    t = np.arange(HALF)
    speed = np.minimum(1, np.minimum(t, HALF - 1 - t) / 16) * 1.5
    for beat, pad in enumerate(SEQUENCE):
        a = INTRO + beat * 2 * HALF
        b = a + 2 * HALF
        samples[a:b, 5] = 1.5
        samples[a:b, 10] = np.r_[speed, -speed]
        samples[b - 24 : b + 30, 1 + pad] = -0.0032
        samples[b - 24 : b + 30, 6 + pad] = 0.5
    samples[:, 0] = samples[:, 11] = samples[:, 10].cumsum() / HZ
    samples[:, 12] = INERTIA * np.diff(samples[:, 10], prepend=0) + DRAG * samples[:, 10] / HZ
    return samples


class BeatTests(unittest.TestCase):
    def setUp(self):
        self.history = fixture()
        self.end = INTRO + HALF * 2

    def test_eight_ordered_hits(self):
        self.assertEqual(Turntable.actions, ("DJ Set",))
        metrics = verify_set(self.history, INERTIA)
        self.assertEqual([b["pad"] for b in metrics["beats"]], [0, 1, 2, 3, 2, 0, 3, 1])

    def test_stuck_closed_and_rehit(self):
        for closed in (slice(None), slice(self.end + 52, self.end + 76)):
            with self.subTest(closed=closed):
                data = self.history.copy()
                data[closed, 1] = -0.003
                data[closed, 6] = 1
                with self.assertRaisesRegex(RuntimeError, "held or out-of-order"):
                    verify_set(data, INERTIA)

    def test_offbeat_correct_pad(self):
        # Preserve all eight press/release edges, move only the first key
        # to an earlier part of the same beat with the finger still loaded.
        cols = [1, 6]
        self.history[: self.end + 48, cols] = np.roll(self.history[: self.end + 48, cols], -112, 0)
        with self.assertRaisesRegex(RuntimeError, "Off-beat"):
            verify_set(self.history, INERTIA)

    def test_wrong_pad(self):
        self.history[:, [1, 2, 6, 7]] = self.history[:, [2, 1, 7, 6]]
        with self.assertRaisesRegex(RuntimeError, "out-of-order"):
            verify_set(self.history, INERTIA)

    def test_no_finger_on_key(self):
        self.history[:, 6] = 0
        with self.assertRaisesRegex(RuntimeError, "Off-beat"):
            verify_set(self.history, INERTIA)

    def test_coasting_in_either_half(self):
        for start in (INTRO, INTRO + HALF):
            data = self.history.copy()
            data[start : start + HALF, 5] = 0
            with self.assertRaisesRegex(RuntimeError, "finger-driven"):
                verify_set(data, INERTIA)

    def test_disjoint_scratch_and_press(self):
        # Both half strokes still have more than enough supported travel.
        self.history[self.end - 24 : self.end, 5] = 0
        with self.assertRaisesRegex(RuntimeError, "coincide"):
            verify_set(self.history, INERTIA)

    def test_external_motor_and_stationary_finger(self):
        for col, error in [(12, "external drive"), (11, "finger-driven"), (0, "external drive")]:
            data = self.history.copy()
            data[:, col] = 0
            with self.assertRaisesRegex(RuntimeError, error):
                verify_set(data, INERTIA)

    def test_wrong_finger_direction(self):
        self.history[:, 11] *= -1
        with self.assertRaisesRegex(RuntimeError, "finger-driven"):
            verify_set(self.history, INERTIA)

    def test_incomplete_or_nonfinite(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            verify_set(self.history[:-1], INERTIA)
        self.history[INTRO, 5] = np.nan
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            verify_set(self.history, INERTIA)


class ConsoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Usd.Stage.Open(str(ROOT / "models/dj_turntable_physics.usdc"))
        cls.model = Usd.Stage.Open(str(ROOT / "models/dj_console.usdc"))

    def test_shared_collision_geometry(self):
        visible = {p.GetPath() for p in self.model.Traverse() if p.IsA(UsdGeom.Mesh)}
        physical = {
            p.GetPath()
            for p in Usd.PrimRange(self.stage.GetDefaultPrim())
            if p.HasAPI(UsdPhysics.CollisionAPI)
        }
        self.assertTrue(visible)
        self.assertEqual(visible, physical)
        for path in visible:
            mesh = self.stage.GetPrimAtPath(path)
            self.assertAlmostEqual(mesh.GetAttribute("physxCollision:contactOffset").Get(), 0.00025)
            self.assertEqual(mesh.GetAttribute("physxCollision:restOffset").Get(), 0)
            self.assertEqual(mesh.GetAttribute("physics:approximation").Get(), "convexHull")
            self.assertTrue(mesh.GetAttribute("physics:collisionEnabled").Get())
            for attr in ("points", "faceVertexIndices", "xformOp:scale"):
                a = self.model.GetPrimAtPath(path).GetAttribute(attr).Get()
                self.assertEqual(a, mesh.GetAttribute(attr).Get())

    def test_passive_joints_and_gravity(self):
        root = self.stage.GetDefaultPrim()
        self.assertTrue(root.GetChild("mount").IsA(UsdPhysics.FixedJoint))
        for name in ("base", "vinyl", "ch_fader", "xfader", "eq_filter", "eq_bass", *PADS):
            prim = root.GetChild(name)
            self.assertFalse(prim.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertEqual(prim.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertFalse(UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get())
            self.assertTrue(
                all(v > 0 for v in UsdPhysics.MassAPI(prim).GetDiagonalInertiaAttr().Get())
            )
            if name == "base":
                continue
            joint = root.GetChild(name + "_joint")
            kind = "angular" if joint.IsA(UsdPhysics.RevoluteJoint) else "linear"
            drive = UsdPhysics.DriveAPI(joint, kind)
            self.assertEqual(drive.GetTargetVelocityAttr().Get(), 0)
            self.assertEqual(drive.GetTargetPositionAttr().Get(), 0)
            self.assertGreater(drive.GetDampingAttr().Get(), 0)
            self.assertEqual(drive.GetStiffnessAttr().Get(), 140 if name in PADS else 0)
            if name in PADS:
                self.assertAlmostEqual(joint.GetAttribute("physics:lowerLimit").Get(), -0.0045)
                self.assertEqual(joint.GetAttribute("physics:upperLimit").Get(), 0)
            if name == "vinyl":
                self.assertAlmostEqual(np.degrees(drive.GetDampingAttr().Get()), DRAG)

    def test_fader_density(self):
        for name in ("ch_fader", "xfader"):
            body = self.stage.GetDefaultPrim().GetChild(name)
            volume = sum(
                ConvexHull(np.asarray(p.GetAttribute("points").Get())).volume
                for p in body.GetChildren()
            )
            density = UsdPhysics.MassAPI(body).GetMassAttr().Get() * 1e6 / volume
            self.assertGreater(density, 1.4)
            self.assertLess(density, 2.7)
