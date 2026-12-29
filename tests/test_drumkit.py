"""Offline USD, controller, contact-to-sound and evidence checks for the quartet."""

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS
from revobench.tabletop.drumkit import Drumkit
from revobench.tabletop.drumkit_audio import (
    SAMPLE_RATE,
    DetectedStickImpact,
    synthesize,
)
from revobench.tabletop.drumkit_motion import (
    AXIS,
    BODIES,
    GRIP,
    HZ,
    KIT,
    LEVER,
    PIECES,
    SIDES,
    STICKS,
    SUBSTEPS,
    TICKS,
    TIP,
    plan,
    strokes,
)
from revobench.tabletop.verify_drumkit import (
    check,
    detect,
    recheck,
    timing,
    verify_grasp,
    verify_mt,
    verify_rig,
)

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src/revobench"
MODEL = ASSETS / "models/drumkit_physics.usdc"


def fixture(piece="snare"):
    """Minimal analytical trace for the detector, never used by the controller."""
    i = PIECES.index(piece) % 2
    index = BODIES.index(piece)
    poses = np.zeros((80, 6, 7))
    poses[:, :, 6] = 1
    poses[:, i, :3] = (0.08, 0, 0.005 - TIP)
    poses[:20, i, 2] += np.arange(20, 0, -1) * 0.0005
    if index < 4:
        poses[20:35, index, 2] = -0.001
    else:
        poses[20:35, index, 3:] = Rotation.from_rotvec([0, 0.01, 0]).as_quat()
    pairs = np.array(
        [[STICKS[i], piece, "olive", "skin" if index < 4 else "bow3_4", "rigid"]]
    )
    rows = np.array(
        [
            [20, 0, 0.004, 0.04, 0.08, 0, 0, 0, 0, 1],
            [21, 0, 0.001, 0.02, 0.08, 0, 0, 0, 0, 1],
        ]
    )
    return poses, pairs, rows


class RigTests(unittest.TestCase):
    def test_peak_counts_tip_loads_but_not_stick_impacts(self):
        task = Drumkit.__new__(Drumkit)
        task.robot = Mock()
        task.read = Mock(return_value=np.zeros((len(BODIES), 7)))
        task.robot.hand.get_link_transforms.return_value = np.zeros((1, 66, 7))
        task.frames, task.samples, task.links, task.reports, task.contacts = [], [], [], [], []
        task.tick, task.plan, task.lo, task.hi = 0, np.zeros((1, 2, 28)), -1, 1
        task.peak = np.zeros((2, 5))
        pairs = [
            (STICKS[0], "left_thumb_DIP_Link"),
            ("right_ring_DIP_Link", STICKS[1]),
            (STICKS[0], "snare"),
        ]
        headers = [
            SimpleNamespace(
                actor0=a, actor1=b, collider0=0, collider1=0, num_contact_data=1, contact_data_offset=i
            )
            for i, (a, b) in enumerate(pairs)
        ]
        point = SimpleNamespace(
            impulse=(0, 0, 0.01), normal=(0, 0, 1), separation=0, position=(0, 0, 0)
        )
        task.robot.sim.get_contact_report.return_value = (headers, [point] * len(headers))
        with patch(
            "revobench.tabletop.drumkit.decode",
            side_effect=lambda name, _: (name, "", name.endswith("_DIP_Link")),
        ):
            task.step()
        expected = np.zeros_like(task.peak)
        expected[0, 0] = expected[1, 3] = 0.01 * HZ / SUBSTEPS
        np.testing.assert_allclose(task.peak, expected)

    def test_native(self):
        self.assertIs(TASKS["drumkit"], Drumkit)
        self.assertEqual(Drumkit.robot, "tabletop_revotron")
        self.assertEqual(PAIRS[Drumkit.target], STICKS)
        q = plan()
        self.assertEqual(q.shape, (TICKS, 2, 28))
        self.assertTrue(12 <= len(q) / 60 <= 16)
        self.assertLess(np.max(abs(np.diff(q[:, :, :7], axis=0))) * 60, 2 * np.pi)
        self.assertEqual(len(list(strokes(0))) + len(list(strokes(1))), 54)
        self.assertEqual(set(KIT), set(PIECES))

    def test_assets_and_grip(self):
        scene = Usd.Stage.Open(str(ASSETS / "scenes/drumkit.usda"))
        self.assertFalse(scene.GetPrimAtPath("/World/Table").IsActive())
        stage = Usd.Stage.Open(str(MODEL))
        verify_rig(stage)
        cache = UsdGeom.XformCache()
        for i, side in enumerate(SIDES):
            palm = scene.GetPrimAtPath(f"/World/Robot/Model/{side}_hand_base_link")
            stick = scene.GetPrimAtPath("/World/Objects/" + STICKS[i])
            local = np.array(
                cache.GetLocalToWorldTransform(stick)
                * cache.GetLocalToWorldTransform(palm).GetInverse()
            )
            np.testing.assert_allclose(
                local[3, :3], GRIP + AXIS[i] * (LEVER - TIP), atol=2e-6
            )
            np.testing.assert_allclose(local[2, :3], AXIS[i], atol=2e-6)
        visible = {
            str(p.GetPath()).removeprefix("/World/Objects")
            for p in Usd.PrimRange(scene.GetPrimAtPath("/World/Objects"))
            if p.IsA(UsdGeom.Gprim)
        }
        visible.add("/Floor")
        physical = {
            str(p.GetPath())
            for p in stage.Traverse()
            if p.HasAPI(UsdPhysics.CollisionAPI)
        }
        self.assertEqual(visible, physical)
        for path in physical:
            p = stage.GetPrimAtPath(path)
            v = scene.GetPrimAtPath(
                ("/World/Studio" if path == "/Floor" else "/World/Objects") + path
            )
            self.assertAlmostEqual(
                p.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
            )
            self.assertEqual(p.GetAttribute("physxCollision:restOffset").Get(), 0.0)
            self.assertNotEqual(UsdGeom.Imageable(v).ComputeVisibility(), "invisible")
            attrs = (
                ("size",)
                if path == "/Floor"
                else ("points", "faceVertexIndices", "faceVertexCounts")
            )
            for attr in attrs:
                self.assertEqual(v.GetAttribute(attr).Get(), p.GetAttribute(attr).Get())
            self.assertEqual(
                cache.GetLocalToWorldTransform(v), cache.GetLocalToWorldTransform(p)
            )

    def test_bow_and_olive_shading(self):
        scene = Usd.Stage.Open(str(ASSETS / "scenes/drumkit.usda"))
        for obj in STICKS + PIECES[2:]:
            prim = scene.GetPrimAtPath("/World/Objects/" + obj)
            if obj in STICKS:
                parts = [prim.GetChild("olive")]
                self.assertGreaterEqual(
                    len(parts[0].GetAttribute("points").Get()), 6 * 40
                )
            else:
                parts = [p for p in prim.GetChildren() if p.GetName().startswith("bow")]
                self.assertGreaterEqual(len(parts), 6 * 96)
            for p in parts:
                mesh = UsdGeom.Mesh(p)
                normals = np.asarray(mesh.GetNormalsAttr().Get())
                self.assertEqual(mesh.GetNormalsInterpolation(), "faceVarying")
                self.assertEqual(
                    len(normals), len(mesh.GetFaceVertexIndicesAttr().Get())
                )
                np.testing.assert_allclose(
                    np.linalg.norm(normals, axis=1), 1, atol=1e-6
                )

    def test_measured_wrap_rejects_hanging_pinch_and_open_finger(self):
        scene = Usd.Stage.Open(str(ASSETS / "scenes/drumkit.usda"))
        cache = UsdGeom.XformCache()

        def pose(p):
            t = np.asarray(cache.GetLocalToWorldTransform(p)).T
            return np.r_[t[:3, 3], Rotation.from_matrix(t[:3, :3]).as_quat()]

        robot = scene.GetPrimAtPath("/World/Robot/Model")
        for i, side in enumerate(SIDES):
            names = [
                p.GetName()
                for p in robot.GetChildren()
                if p.GetName().startswith(side + "_")
            ]
            links = np.stack([pose(robot.GetChild(n)) for n in names])[None]
            tool = pose(scene.GetPrimAtPath("/World/Objects/" + STICKS[i]))[None]
            accepted = verify_grasp(links, names, tool, side)
            self.assertLess(accepted["max_palm_gap_mm"], 4)
            # Recreate the old fingertip pinch with the handle hanging 88 mm
            # along the palm normal and the web still pointing at the olive.
            palm = links[0, names.index(side + "_hand_base_link")]
            hand = Rotation.from_quat(palm[3:])
            hanging = np.r_[
                palm[:3] + hand.apply([0.088, 0, 0.125]),
                (
                    hand * Rotation.from_euler("x", (1 - 2 * i) * 90, degrees=True)
                ).as_quat(),
            ][None]
            with self.assertRaisesRegex(RuntimeError, "Palm too far"):
                verify_grasp(links, names, hanging, side)
            for digit in ("index", "middle", "ring", "little"):
                opened = links.copy()
                finger = f"{side}_{digit}_"
                pip, dip = [
                    names.index(finger + part + "_Link") for part in ("PIP", "DIP")
                ]
                opened[:, dip, 3:] = opened[:, pip, 3:]
                with self.assertRaisesRegex(RuntimeError, "Open finger wrap"):
                    verify_grasp(opened, names, tool, side)

    def test_tripods_meet_the_stage(self):
        stage = Usd.Stage.Open(str(MODEL))
        cache = UsdGeom.XformCache()
        floor = stage.GetPrimAtPath("/Floor")
        m = np.array(cache.GetLocalToWorldTransform(floor))
        z = m[3, 2] + 0.5 * floor.GetAttribute("size").Get() * m[2, 2]
        self.assertAlmostEqual(z, 0, delta=1e-7)
        for name in PIECES:
            stand = stage.GetPrimAtPath("/" + name + "_stand")
            feet = [p for p in stand.GetChildren() if p.GetName().startswith("foot_")]
            self.assertEqual(len(feet), 3)
            for foot in feet:
                t = np.array(cache.GetLocalToWorldTransform(foot))
                world = (
                    np.array(foot.GetAttribute("points").Get()) @ t[:3, :3] + t[3, :3]
                )
                self.assertAlmostEqual(world[:, 2].min(), z, delta=1e-7)

    def test_reject_weld_and_motor(self):
        stage = Usd.Stage.Open(str(MODEL))
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            lock = UsdPhysics.FixedJoint.Define(stage, "/weld")
            lock.CreateBody1Rel().SetTargets(["/" + STICKS[1]])
            with self.assertRaises(RuntimeError):
                verify_rig(stage)
            stage.RemovePrim("/weld")
            joint = stage.GetPrimAtPath("/suspension/ride")
            swing = UsdPhysics.LimitAPI(joint, "rotX")
            swing.GetLowAttr().Set(1)
            with self.assertRaises(RuntimeError):
                verify_rig(stage)
            swing.GetLowAttr().Clear()
            UsdPhysics.DriveAPI(joint, "rotY").GetTargetVelocityAttr().Set(5)
            with self.assertRaises(RuntimeError):
                verify_rig(stage)


class ImpactTests(unittest.TestCase):
    def test_measured_attacks(self):
        self.assertEqual(SAMPLE_RATE, 48000)
        for piece in PIECES:
            events = detect(*fixture(piece))
            self.assertEqual(len(events), 1)
            hit = events[0]
            self.assertEqual(hit.piece, piece)
            self.assertEqual(hit.sample, 2100)
            self.assertAlmostEqual(hit.normal_speed_mps, 0.24)
            self.assertAlmostEqual(hit.normal_impulse_ns, 0.004)
            self.assertGreater(hit.response_m, 0.0007)
            pcm = synthesize(events)
            self.assertEqual(pcm.shape[1], 2)
            self.assertFalse(pcm[: hit.sample].any())
            self.assertTrue(pcm[hit.sample : hit.sample + 100].any())
            self.assertFalse(np.array_equal(pcm[:, 0], pcm[:, 1]))
            np.testing.assert_array_equal(pcm, synthesize(events))
            with self.assertRaises(ValueError):
                synthesize(events * 2)
        self.assertEqual(synthesize([]).size, 0)
        with self.assertRaises(TypeError):
            synthesize(strokes(0))

    def test_requires_impulse_speed_and_deflection(self):
        for piece in PIECES:
            poses, pairs, rows = fixture(piece)
            self.assertFalse(detect(poses, pairs, rows[:0]))
            frozen = poses.copy()
            frozen[:, BODIES.index(piece)] = poses[0, BODIES.index(piece)]
            with self.assertRaises(RuntimeError):
                detect(frozen, pairs, rows)
            poses[18] = poses[19]
            with self.assertRaises(RuntimeError):
                detect(poses, pairs, rows)
            pairs[0, 2] = "shaft"
            with self.assertRaises(RuntimeError):
                detect(poses, pairs, rows)

    def test_cymbal_cannot_substitute_translation_for_swing(self):
        poses, pairs, rows = fixture("ride")
        index = BODIES.index("ride")
        poses[20:35, index] = poses[0, index]
        poses[20:35, index, 2] = -0.001
        with self.assertRaisesRegex(RuntimeError, "No cymbal tilt"):
            detect(poses, pairs, rows)

    def test_one_to_one(self):
        hits = [
            DetectedStickImpact(
                j * SUBSTEPS - 1, STICKS[i], p, 0.004, 0.21, 0.5, 0.0005, "hit"
            )
            for i in range(2)
            for j, p, _ in strokes(i)
        ]
        self.assertEqual(timing(hits)["hit_rate"], 1)
        for altered in (
            hits[1:],
            hits + [hits[0]],
            hits[1:] + [replace(hits[0], step=0)],
        ):
            with self.assertRaises(RuntimeError):
                timing(altered)

    def test_tactile_desync(self):
        with self.assertRaises(RuntimeError):
            verify_mt({"steps": np.arange(1, TICKS + 1) * SUBSTEPS})

    @unittest.skipUnless(
        (ROOT / "build/review_drumkit/trace.npz").exists(), "Run native capture first"
    )
    def test_native_recording(self):
        result = recheck(ROOT / "build/review_drumkit")
        self.assertEqual(result["audio"]["events"], result["rhythm"]["hits"])
        self.assertEqual(len(result["rhythm"]["pieces"]), 4)
        self.assertEqual(result["rhythm"]["hit_rate"], 1)
        self.assertEqual(result["hardware_or_floor_contacts"], 0)
        self.assertGreater(result["first_loaded_step"], 0)
        for side in SIDES:
            self.assertGreaterEqual(result[side]["min_loaded_digits_per_substep"], 3)
            self.assertGreaterEqual(result["mt"][side]["min_digits"], 3)
            self.assertLessEqual(result[side]["max_palm_gap_mm"], 4)
            self.assertGreaterEqual(result[side]["palm_loaded_fraction"], 0.8)
            self.assertGreaterEqual(result[side]["mean_palm_normal_n"], 1)
            self.assertEqual(len(result[side]["wrap"]), 4)
            for finger in result[side]["wrap"].values():
                self.assertGreaterEqual(finger["min_total_deg"], 210)
        self.assertEqual(result["safety"]["robot_self_contacts"], 0)
        self.assertLess(result["mt"]["max_matrix_error"], 2e-6)
        self.assertGreaterEqual(result["opening_deg"][0], 60)
        self.assertLessEqual(result["opening_deg"][1], 90)

    @unittest.skipUnless(
        (ROOT / "build/review_drumkit/trace.npz").exists(), "Run native capture first"
    )
    def test_fingers_cannot_replace_palm_load(self):
        path = ROOT / "build/review_drumkit"
        with (
            np.load(path / "trace.npz") as trace,
            np.load(path / "physics.npz") as data,
        ):
            physics = dict(data)
            palm = np.flatnonzero(
                (physics["pairs"] == "left_palm_rubber_link").any(axis=1)
            )
            self.assertGreater(len(palm), 0)
            contacts = physics["contacts"]
            contacts[np.isin(contacts[:, 1], palm), 2] = 0
            with self.assertRaisesRegex(RuntimeError, "Weak palm support on left"):
                check(trace, physics)


if __name__ == "__main__":
    unittest.main()
