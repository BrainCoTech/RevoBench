"""Asset integrity, physical acceptance and adversarial replays for Pack pieces."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS
from revobench.tabletop.tetris import PackTetris, plan
from revobench.tabletop.verify_tetris import (
    BASE,
    BODIES,
    CELLS,
    DIGITS,
    HANDS,
    HEIGHT,
    HOLD,
    MASSES,
    ORIGIN,
    PITCH,
    RATE,
    SIDES,
    START,
    TARGET,
    TASK,
    WIDTH,
    blanks,
    placement,
    separation,
    verify,
    verify_mt,
)

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
MODELS = ROOT / "models"
COUNT = 2400


def rotation(angle):
    return Rotation.from_euler("z", angle, degrees=True)


def goal(name):
    return np.r_[PITCH * np.array(TARGET[name]), BASE]


def fixture():
    """Analytic unit vectors for the verifier only. The skill reads no fixtures."""
    rows = np.arange(COUNT)
    poses = np.zeros((COUNT, 5, 7))
    poses[:, :, 6] = 1
    poses[:, :, :3] = ORIGIN
    hands = np.zeros((COUNT, 2, 7))
    hands[:, :, :3] = [[-0.4, 0.36, 1.10], [0.4, 0.36, 1.10]]
    hands[:, :, 3:] = Rotation.from_matrix([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).as_quat()
    pairs, events = [], []

    def add(a, b, mask, part="", pad=False):
        indices = rows[mask]
        values = np.zeros((len(indices), 10))
        values[:, 0] = indices + 1
        values[:, 1] = len(pairs)
        values[:, 2:4] = (0.22, 1.1) if pad else (0.49, 0.02)
        values[:, 6] = 1
        pairs.append((a, b, "soft" if pad else "rigid", part))
        events.append(values)

    add("frame", "desk", rows >= 0, "floor")
    for j, name in enumerate(CELLS):
        start = 240 + j * 280
        stop = start + 240
        u = ((rows - start) / (stop - start)).clip(0, 1)
        t = (2 * u - 0.5).clip(0, 1)
        x, y, yaw = START[name]
        points = (1 - t[:, None]) * [x, y, 0] + t[:, None] * goal(name)
        points[:, 2] += 65 * np.sin(np.pi * u)
        poses[:, j + 1, :3] += points / 1000
        poses[:, j + 1, 3:] = rotation((1 - t) * yaw).as_quat()
        add(name, "desk", rows < start)
        add(name, "frame", rows >= stop, "floor")
        for digit in DIGITS:
            add(
                f"{HANDS[name]}_{digit}_DIP_Link",
                name,
                (rows >= start - 8) & (rows < stop + 12),
                pad=True,
            )
    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    links = [
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0.0
    ]
    return {
        "task": TASK,
        "rate_hz": RATE,
        "steps": rows + 1,
        "ticks": COUNT // 8,
        "plan_ticks": COUNT // 8,
        "robot_links": links,
        "body_order": BODIES,
        "masses_kg": list(MASSES.values()),
        "materials": [[0.34, 0.29, 0], *[[0.95, 0.90, 0]] * 4],
        "poses_m_xyzw": poses,
        "hands_m_xyzw": hands,
        "elbow_m": np.ones((COUNT, 2)),
        "pairs": pairs,
        "contacts": np.vstack(events),
    }


class Assets(unittest.TestCase):
    def test_native_skill_and_joint_only_motion(self):
        self.assertIs(TASKS[TASK], PackTetris)
        self.assertEqual(PAIRS[PackTetris.target], (("tee", "bar"), ("zig", "ell")))
        self.assertEqual(PackTetris.robot, "tabletop_revotron")
        motion = Usd.Stage.Open(str(MODELS / f"{TASK}_motion.usdc"))
        self.assertEqual(len(list(motion.Traverse())), 1)
        self.assertEqual(
            {a.GetName() for a in motion.GetDefaultPrim().GetAuthoredAttributes()},
            {"tickHz", "jointTargetsRad"},
        )
        sim = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
        joints = sim.GetPrimAtPath("/revotron_bimanual/joints")
        names = []
        for s in SIDES:
            names.extend(f"Joint{i}_{s[0].upper()}" for i in range(1, 8))
            for finger in DIGITS:
                prefix = ("CMP", "CMR") if finger == "thumb" else ("MPR",)
                names.extend(f"{s}_{finger}_{j}_joint" for j in (*prefix, "MCP", "PIP", "DIP"))
        attrs = ("physics:lowerLimit", "physics:upperLimit", "drive:angular:physics:targetPosition")
        values = np.deg2rad(
            [[joints.GetChild(n).GetAttribute(a).Get() for a in attrs] for n in names]
        ).reshape(2, 28, 3)
        robot = SimpleNamespace(bounds=values[:, :, :2], home=values[:, :, 2])
        commands = plan(robot)
        self.assertEqual(len(commands), 2030)
        self.assertEqual(commands[0][1].shape, (56,))
        for letter in "ZTLI":
            self.assertIn(f"{letter}  /  Fit", [name for name, _ in commands])
        np.testing.assert_allclose(commands[-1][1], robot.home.ravel(), atol=1e-6)

    def test_identical_free_meshes(self):
        scene = Usd.Stage.Open(str(ROOT / "scenes" / f"{TASK}.usda"))
        sim = Usd.Stage.Open(str(MODELS / f"{TASK}_physics.usdc"))
        self.assertTrue(scene.GetPrimAtPath("/World/Robot/Model"))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in sim.Traverse()))
        self.assertEqual(
            {p.GetName() for p in sim.GetPrimAtPath("/Objects").GetChildren()}, set(BODIES)
        )
        for name in BODIES:
            visual = scene.GetPrimAtPath("/World/Objects/" + name)
            body = sim.GetPrimAtPath("/Objects/" + name)
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), MASSES[name])
            self.assertEqual(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(visual).GetLocalTransformation(),
            )
            solids = body.GetChildren()
            self.assertEqual(len(solids), 5 if name == "frame" else len(blanks(name)))
            self.assertEqual(len(solids), len(visual.GetChildren()))
            for m in solids:
                v = visual.GetChild(m.GetName())
                self.assertTrue(m.HasAPI(UsdPhysics.CollisionAPI))
                self.assertEqual(m.GetAttribute("physics:approximation").Get(), "convexHull")
                self.assertAlmostEqual(
                    m.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(m.GetAttribute("physxCollision:restOffset").Get(), 0)
                for field in ("points", "faceVertexIndices", "faceVertexCounts"):
                    self.assertEqual(m.GetAttribute(field).Get(), v.GetAttribute(field).Get())
                self.assertTrue(v.GetAttribute("primvars:st").Get())
                points = np.asarray(m.GetAttribute("points").Get()) * 1000
                if name in CELLS:
                    self.assertAlmostEqual(points[:, 2].min(), 0)
                    self.assertAlmostEqual(points[:, 2].max(), HEIGHT, places=4)
                material = UsdShade.MaterialBindingAPI(m).ComputeBoundMaterial("physics")[0]
                friction = [
                    material.GetPrim().GetAttribute("physics:" + key).Get()
                    for key in ("staticFriction", "dynamicFriction", "restitution")
                ]
                expected = [0.34, 0.29, 0] if name == "frame" else [0.95, 0.90, 0]
                np.testing.assert_allclose(friction, expected)
        texture = scene.GetPrimAtPath("/World/Wood/color").GetAttribute("inputs:file").Get()
        self.assertTrue(Path(texture.resolvedPath).is_file())

    def test_nominal_geometry(self):
        points = np.vstack([np.array(c) + TARGET[n] for n, c in CELLS.items()])
        self.assertEqual(len(np.unique(points, axis=0)), 16)
        xyz = np.array([[np.zeros(3), *map(goal, CELLS)]])
        rot = np.tile(np.eye(3), (1, 5, 1, 1))
        for j, name in enumerate(CELLS, 1):
            self.assertEqual(placement(name, xyz[:, j], rot[:, j])["error_mm"], 0)
        self.assertAlmostEqual(separation(xyz, rot), PITCH - WIDTH)
        self.assertTrue(2 <= PITCH - WIDTH <= 3)


class Rejections(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        self.p = self.data["poses_m_xyzw"]
        self.events = self.data["contacts"]

    def reject(self, message):
        with self.assertRaisesRegex(RuntimeError, message):
            verify(self.data)

    def test_success(self):
        result = verify(self.data)
        self.assertEqual(result["hold_s"], 2)
        self.assertEqual(result["safety"]["robot_links_reporting"], 66)
        for v in result["pieces"].values():
            self.assertGreater(v["lift_mm"], 50)
            self.assertEqual(v["min_loaded_digits"], 5)

    def test_offset(self):
        self.p[-HOLD:, 2, 1] += 0.00301
        self.reject("translation")

    def test_yaw(self):
        self.p[-HOLD:, 2, 3:] = rotation(-5.01).as_quat()
        self.reject("yaw")

    def test_rotated_corner_past_rim(self):
        self.p[-HOLD:, 1, 0] += 0.0028
        self.p[-HOLD:, 1, 3:] = rotation(4.9).as_quat()
        self.reject("walls")

    def test_no_lift(self):
        self.p[240:480, 1, 2] = ORIGIN[2]
        self.reject("not lifted")

    def test_no_rotation_during_carry(self):
        self.p[240:480, 1, 3:] = rotation(0).as_quat()
        self.reject("rotation")

    def test_overlap_inside_pose_budget(self):
        self.p[-HOLD:, 3, 0] -= 0.0015
        self.p[-HOLD:, 4, 0] += 0.0015
        self.reject("Overlapping")

    def test_reported_piece_contact(self):
        self.data["pairs"].append(("ell", "bar", "rigid", ""))
        self.events[-1, 1] = len(self.data["pairs"]) - 1
        self.reject("Piece collision")

    def test_stack(self):
        self.p[-HOLD:, 4, 2] += HEIGHT / 1000
        self.reject("translation|floor")

    def test_short_settle(self):
        point = (self.events[:, 0] == COUNT - HOLD + 1) & (self.events[:, 1] != 0)
        self.events[point, 2] = 0
        self.reject("2 s")

    def test_held_or_uncleared(self):
        self.data["hands_m_xyzw"][-HOLD, 1, 2] = 0.99
        self.reject("withdrawn")

    def test_hand_still_touching_at_start_of_hold(self):
        i = self.data["pairs"].index(("left_thumb_DIP_Link", "bar", "soft", ""))
        self.events[np.flatnonzero(self.events[:, 1] == i)[-1], 0] = COUNT - HOLD + 1
        self.reject("2 s")

    def test_sliding_on_floor_within_goal_tolerance(self):
        self.p[-HOLD:, 2, 0] += np.linspace(0.001, 0, HOLD)
        self.reject("Unstable")

    def test_wrong_hand(self):
        i = self.data["pairs"].index(("right_thumb_DIP_Link", "zig", "soft", ""))
        self.data["pairs"][i] = ("left_thumb_DIP_Link", "zig", "soft", "")
        self.reject("Unexpected contact")

    def test_downward_load_is_not_support(self):
        i = self.data["pairs"].index(("tee", "frame", "rigid", "floor"))
        self.events[self.events[:, 1] == i, 6] = -1
        self.reject("2 s")

    def test_rim_support(self):
        i = self.data["pairs"].index(("zig", "frame", "rigid", "floor"))
        self.data["pairs"][i] = ("zig", "frame", "rigid", "rail0")
        self.reject("rim")

    def test_reverse_grip(self):
        self.data["hands_m_xyzw"][300, 1, 3:] = Rotation.from_euler(
            "y", -90, degrees=True
        ).as_quat()
        self.reject("Palm turned up")

    def test_side_grip(self):
        self.data["hands_m_xyzw"][300, 1, 3:] = [0, 0, 1, 0]
        self.reject("Palm turned up|wrist roll")

    def test_arm_safety(self):
        self.data["elbow_m"][1, 0] = 1.271
        self.reject("Elbow")

    def test_rigid_budget(self):
        self.events[0, 3] = 0.501
        self.reject("Rigid penetration")

    def test_lost_grip(self):
        self.events[self.events[:, 0] == 300, 2] = 0
        self.reject("Lost grip")

    def test_missed_report(self):
        self.data["steps"][50] = 50
        self.reject("Incomplete physics")


class Tactile(unittest.TestCase):
    def setUp(self):
        self.metrics = verify(fixture())
        self.ticks = COUNT // 8
        self.regions = {s: [d + "_tip" for d in DIGITS] + ["palm"] * 446 for s in SIDES}
        self.frames = []
        for i in range(self.ticks // 2 + 27):
            sample = {
                "frame": i,
                "tick": min(self.ticks, max(0, i - 10) * 2),
                "stage_error": 0,
                "mesh_error_mm": 0,
            }
            for side, names in zip(SIDES, PAIRS[PackTetris.target], strict=True):
                sample[side] = {
                    "targets": ["/World/Objects/" + name for name in names],
                    "depth_mm": [1, 2, 1, 0, 0],
                    "pressure": [0.5, 0.2, 0.3] + [0] * 448,
                }
            self.frames.append(sample)

    def check(self):
        return verify_mt(self.frames, self.regions, self.metrics, self.ticks)

    def test_fingers(self):
        self.assertEqual(self.check()["zig"]["min_digits"], 3)

    def test_same_digit_pressure(self):
        self.frames[30]["right"]["pressure"][:5] = [0.5, 0.4, 0, 0.7, 0]
        with self.assertRaisesRegex(RuntimeError, "multi-finger"):
            self.check()

    def test_wrong_target(self):
        self.frames[30]["right"]["targets"].pop()
        with self.assertRaisesRegex(RuntimeError, "target"):
            self.check()

    def test_one_frame_lag(self):
        self.frames[30]["tick"] -= 2
        with self.assertRaisesRegex(RuntimeError, "synchronized"):
            self.check()
