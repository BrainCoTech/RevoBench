"""Analytic traces and scan/drive regressions for the bottom-book skill."""

import hashlib
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS
from revobench.tabletop.bottom_book import ExtractBottomBook, plan
from revobench.tabletop.verify_bottom_book import (
    BODIES,
    DIGITS,
    HOLD,
    MASSES,
    MODELS,
    ORIGIN,
    RATE,
    SIDES,
    TASK,
    TICKS,
    WORK,
    N,
    check_rest,
    clock_limits,
    contacts,
    expected_links,
    measure,
    verify,
    verify_mt,
)


def fixture():
    """Independent observations of a level lift, straight draw and supported return."""
    step = np.arange(1, N + 1)
    t = step / 8

    def ramp(begin, duration):
        return np.clip((t - begin) / duration, 0, 1)

    poses = np.zeros((N, 3, 7))
    poses[:, :, 6] = 1
    poses[:, 0, :3] = [-28, -142, 11.545]
    poses[:, 0, 0] += 162 * ramp(310, 98)
    poses[:, 1, :3] = [-77, -142, 32.09]
    poses[:, 1, 2] += 14 * ramp(245, 34) - 37.09 * ramp(458, 60)
    poses[:, 2, :3] = poses[:, 1, :3] + [41.5, -10, 51.5]
    poses[:, :, :3] = ORIGIN + poses[:, :, :3] / 1000
    hands = np.zeros((N, 2, 7))
    hands[:, :, 3:] = Rotation.from_euler("y", 90, degrees=True).as_quat()

    pairs = []
    events = []

    def add(a, b, mask, force, kind="rigid"):
        j = len(pairs)
        pairs.append((a, b, kind, "surface", "surface"))
        reports = np.zeros((int(mask.sum()), 10))
        reports[:, 0] = step[mask]
        reports[:, 1] = j
        reports[:, 2] = np.broadcast_to(force, step.shape)[mask]
        reports[:, 3] = 0.01 if kind == "rigid" else 2.5
        reports[:, 6] = 1
        if kind == "soft":
            offset = (0, -53 if "thumb" in a else 53, 3) if b == "notebook" else (50, 0, 11)
            reports[:, 7:] = poses[mask, BODIES.index(b), :3] + np.array(offset) / 1000
        events.append(reports)

    stack = (MASSES[1] + MASSES[2]) * 9.81
    add("book", "desk", t > 0, MASSES[0] * 9.81 + stack * (t <= 245))
    add("notebook", "book", t <= 245, stack)
    add("clock", "notebook", t > 0, MASSES[2] * 9.81)
    add("notebook", "desk", t >= 518, stack)
    for side, target, (first, last) in zip(SIDES, ("notebook", "book"), WORK, strict=True):
        for finger in DIGITS[:3]:
            add(side + "_" + finger + "_DIP_Link", target, (t > first - 1) & (t <= last), 2, "soft")
    events = np.vstack(events)
    return {
        "task": TASK,
        "rate_hz": RATE,
        "body_order": BODIES,
        "ticks": TICKS,
        "plan_ticks": TICKS,
        "steps": step,
        "robot_links": sorted(expected_links()),
        "masses_kg": MASSES.copy(),
        "materials": [[0.30, 0.25, 0], [0.85, 0.75, 0], [0.85, 0.75, 0]],
        "hand_materials": [[0.95, 0.85, -280], [0.95, 0.85, 0]],
        "pairs": pairs,
        "contacts": events[events[:, 0].argsort()],
        "poses_m_xyzw": poses,
        "hands_m_xyzw": hands,
        "home_rad": np.zeros((2, 28)),
        "joints_rad": np.zeros((N, 2, 28)),
        "elbow_m": np.full((N, 2), 1.1),
    }


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()
        cls.pos, cls.rot = measure(cls.data["poses_m_xyzw"])
        cls.support, cls.touch, _, _ = contacts(cls.data, expected_links(), cls.pos, cls.rot)

    def test_unload_then_draw(self):
        result = verify(self.data)
        self.assertAlmostEqual(result["lift_mm"], 14)
        self.assertEqual(result["settle_s"], 2)
        self.assertGreater(result["final_gap_mm"], 20)
        self.assertEqual(result["safety"]["robot_links_reporting"], 66)

    def test_touch_clock_either_hand_even_one_substep(self):
        for side in SIDES:
            new = (side + "_index_DIP_Link", "clock", "soft", "pad", "clock_mesh")
            row = [N, len(self.data["pairs"]), 0.01, 0, 0, 0, 1, 0, 0, 0]
            changed = dict(
                self.data,
                pairs=self.data["pairs"] + [new],
                contacts=np.vstack((self.data["contacts"], row)),
            )
            with self.assertRaisesRegex(RuntimeError, "touched clock"):
                verify(changed)

    def test_moving_frame_and_slip(self):
        pos = self.pos.copy()
        pos[3000, 2, 0] -= 19.99
        self.assertAlmostEqual(clock_limits(pos, self.rot)["clock_shift_mm"], 19.99)
        pos[3000, 2, 0] -= 0.02
        with self.assertRaisesRegex(RuntimeError, "Clock slipped"):
            clock_limits(pos, self.rot)
        pos = self.pos.copy()
        pos[3000, 2, 0] += 10
        with self.assertRaisesRegex(RuntimeError, "outside notebook"):
            clock_limits(pos, self.rot)

    def test_absolute_and_relative_tilt(self):
        for clock, note in ((15.01, 0), (10, -6)):
            rot = self.rot.copy()
            rot[3610, 1:] = Rotation.from_euler("x", [note, clock], degrees=True).as_matrix()
            with self.assertRaisesRegex(RuntimeError, "Clock tilted"):
                clock_limits(self.pos, rot)

    def test_incomplete_extraction(self):
        poses = self.data["poses_m_xyzw"].copy()
        old = poses[:, 0, 0].copy()
        poses[:, 0, 0] = np.minimum(poses[:, 0, 0], 0.095)
        events = self.data["contacts"].copy()
        right = events[:, 1] >= 7
        events[right, 7] += (poses[:, 0, 0] - old)[events[right, 0].astype(int) - 1]
        with self.assertRaisesRegex(RuntimeError, "Incomplete extraction"):
            verify(dict(self.data, poses_m_xyzw=poses, contacts=events))

    def test_wrong_contact_surface(self):
        for pair, message in ((4, "opposite notebook"), (7, "exposed cover")):
            events = self.data["contacts"].copy()
            events[events[:, 1] == pair, 7:] = ORIGIN
            with self.assertRaisesRegex(RuntimeError, message):
                verify(dict(self.data, contacts=events))

    def test_draw_with_weight_still_on_book(self):
        extra = np.array([350 * 8, 1, 0.7, 0, 0, 0, 1, 0, 0, 0])
        events = np.vstack((self.data["contacts"], extra))
        with self.assertRaisesRegex(RuntimeError, "Lift before pulling"):
            verify(dict(self.data, contacts=events[events[:, 0].argsort()]))

    def test_missing_grasp_one_substep(self):
        rows = self.data["contacts"].copy()
        rows[(rows[:, 0] == 3001) & (rows[:, 1] == 4), 2] = 0
        with self.assertRaisesRegex(RuntimeError, "Lost left pad"):
            verify(dict(self.data, contacts=rows))

    def test_short_settle_and_no_real_support(self):
        joints, home = self.data["joints_rad"], self.data["home_rad"]
        with self.assertRaisesRegex(RuntimeError, "two seconds"):
            check_rest(self.pos[-HOLD + 1 :], self.rot, self.support, self.touch, joints, home)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            verify(dict(self.data, steps=self.data["steps"][:-1]))
        loads = self.support.copy()
        loads[-HOLD, 3] = 0
        with self.assertRaisesRegex(RuntimeError, "Missing final"):
            check_rest(self.pos, self.rot, loads, self.touch, joints, home)
        changed = joints.copy()
        changed[-HOLD, 0, 0] = 0.45
        with self.assertRaisesRegex(RuntimeError, "withdraw"):
            check_rest(self.pos, self.rot, self.support, self.touch, changed, home)

    def test_upturned_palm_or_poor_wrist_roll(self):
        for j in range(2):
            for angle in (-90, 10):
                hands = self.data["hands_m_xyzw"].copy()
                hands[2801, j, 3:] = Rotation.from_euler("y", angle, degrees=True).as_quat()
                with self.assertRaisesRegex(RuntimeError, "Palm turned up|wrist roll"):
                    verify(dict(self.data, hands_m_xyzw=hands))

    def test_safety_evidence(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete robot"):
            verify(dict(self.data, robot_links=self.data["robot_links"][:-1]))
        rows = self.data["contacts"].copy()
        rows[0, 3] = 0.501
        with self.assertRaisesRegex(RuntimeError, "Rigid penetration"):
            verify(dict(self.data, contacts=rows))
        elbows = self.data["elbow_m"].copy()
        elbows[450, 1] = 1.271
        with self.assertRaisesRegex(RuntimeError, "Elbow height"):
            verify(dict(self.data, elbow_m=elbows))


class Tactile(unittest.TestCase):
    def test_both_work_intervals_and_zero_lag(self):
        for rate in (30, 60):
            t = np.arange(60 // rate, TICKS + 1, 60 // rate)
            depth = np.zeros((len(t), 2, 5))
            depth[:, :, :3] = 1.5
            pressure = 0.25 * depth
            mt = verify_mt(t, depth, pressure, rate=rate)
            self.assertEqual([mt[s]["min_digits"] for s in SIDES], [3, 3])
            with self.assertRaisesRegex(RuntimeError, "shifted"):
                verify_mt(t + 1, depth, pressure, rate=rate)
            for j, side in enumerate(SIDES):
                # Three responses on each modality but only two shared fingertips.
                invalid = pressure.copy()
                invalid[t == 350, j] = [0.1, 0.2, 0, 0.7, 0]
                with self.assertRaisesRegex(RuntimeError, side):
                    verify_mt(t, depth, invalid, rate=rate)


class Scene(unittest.TestCase):
    def test_public_registration_and_joint_only_commands(self):
        self.assertIs(TASKS[TASK], ExtractBottomBook)
        self.assertEqual(PAIRS[ExtractBottomBook.target], ("notebook", "book"))
        self.assertEqual(ExtractBottomBook.robot, "tabletop_revotron")
        stage = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
        self.assertEqual(len(list(stage.Traverse())), 1)
        root = stage.GetDefaultPrim()
        self.assertEqual(
            {a.GetName() for a in root.GetAuthoredAttributes()}, {"tickHz", "jointTargetsRad"}
        )
        q = np.asarray(root.GetAttribute("jointTargetsRad").Get()).reshape(TICKS, 2, 28)
        bounds = np.broadcast_to([-np.pi, np.pi], (2, 28, 2))
        self.assertEqual(len(plan(SimpleNamespace(home=q[0], bounds=bounds))), TICKS)
        self.assertGreater(np.abs(q - q[0]).max(axis=0).max(axis=1).min(), 0.5)

    def test_scans_visual_collision_and_free_bodies(self):
        scene = Usd.Stage.Open(str(MODELS.parent / "scenes" / (TASK + ".usda")))
        stage = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse()))
        bodies = stage.GetPrimAtPath("/Objects").GetChildren()
        self.assertEqual(tuple(p.GetName() for p in bodies), BODIES)
        triangles = (39140, 39138, 37686)
        digests = (
            "92d6e8f9bbbf0651fad8802cc625af3547f4263cd08d4c27ac8f3e21b8b39ba3",
            "eff617032eee797c2277c7781025d7093f7bda4f839269884df8483ebffbf79c",
            "e3b9f639f77f5c5201d0c158752188ead8e57bc0fde045eb1b8de5b0a96243b0",
        )
        for i, body in enumerate(bodies):
            name = body.GetName()
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertFalse(body.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), MASSES[i])
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            visual = scene.GetPrimAtPath("/World/Objects/" + name)
            self.assertEqual(
                [p.GetName() for p in body.GetChildren()],
                [p.GetName() for p in visual.GetChildren()],
            )
            count = 0
            for mesh in body.GetChildren():
                displayed = visual.GetChild(mesh.GetName())
                self.assertTrue(mesh.IsA(UsdGeom.Mesh) and mesh.HasAPI(UsdPhysics.CollisionAPI))
                self.assertEqual(mesh.GetAttribute("physics:approximation").Get(), "convexHull")
                self.assertAlmostEqual(
                    mesh.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(mesh.GetAttribute("physxCollision:restOffset").Get(), 0.0)
                for key in ("points", "faceVertexIndices", "faceVertexCounts"):
                    np.testing.assert_array_equal(
                        mesh.GetAttribute(key).Get(), displayed.GetAttribute(key).Get()
                    )
                count += len(mesh.GetAttribute("faceVertexCounts").Get())
                self.assertEqual(
                    len(displayed.GetAttribute("primvars:st").Get()),
                    len(mesh.GetAttribute("points").Get()),
                )
            self.assertEqual(count, triangles[i])
            texture = MODELS.parent / "textures" / f"{TASK}_{name}.png"
            with Image.open(texture) as im:
                self.assertEqual(im.size, (2048, 2048))
                im.verify()
            self.assertEqual(hashlib.sha256(texture.read_bytes()).hexdigest(), digests[i])
