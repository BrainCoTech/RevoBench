"""Offline geometry, pass, contact and tactile checks for the baseball skill."""

import hashlib
import unittest

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, RollAndCatch
from revobench.tabletop.verify_roll import (
    BODIES,
    DIGITS,
    HZ,
    MASSES,
    MATERIALS,
    MODELS,
    ORIGIN,
    RADIUS,
    SIDES,
    START,
    SUBSTEPS,
    TASK,
    reporting_names,
    verify,
    verify_mt,
)


def fixture():
    """An analytic pass in SI units, independent of the skill's own timing."""
    n = 2400
    names = sorted(reporting_names())
    links = np.zeros((n, len(names), 7))
    links[:, :, 6] = 1
    for side, x in zip(SIDES, [-0.14, 0.19], strict=True):
        links[:, names.index("Link4_" + side[0].upper()), 2] = 1.07
        hand = links[:, names.index(side + "_hand_base_link")]
        hand[:, :3] = [x, 0.28, 0.96]
        hand[:, 3:] = Rotation.from_euler(
            "y", 32 if side == "left" else 142, degrees=True
        ).as_quat()
        if side == "left":
            hand[1320:, 3:] = Rotation.from_euler("y", 90, degrees=True).as_quat()
        else:
            hand[:, 0] -= 0.0005 * np.clip(np.arange(n) - 100, 0, 100)
            hand[:, 2] += 0.001 * np.clip(np.arange(n) - 200, 0, 90)
    pos = np.full((n, 3), [START, 0.0, RADIUS])
    pos[:, 0] -= np.clip(np.arange(n) - 100, 0, 600) * 0.5
    pos[1400:1881, 2] += 75 * np.sin(np.clip(np.linspace(0, 1.3, 481), 0, 0.5) * np.pi) ** 2
    pos[1641:1881, 2] = pos[1639:1399:-1, 2]
    poses = np.zeros((n, 2, 7))
    poses[:, 0, :3] = ORIGIN + pos * 0.001
    poses[:, 1, :3] = ORIGIN + [0, -0.230, 0.047]
    poses[:, 0, 3:] = Rotation.from_euler("y", (pos[:, 0] - START) / RADIUS).as_quat()
    poses[:, 1, 6] = 1
    velocity = np.zeros((n, 6))
    velocity[1:, :3] = np.diff(pos, axis=0) * HZ / 1000
    velocity[:, 4] = velocity[:, 0] * 1000 / RADIUS
    contacts = []
    for i in range(n):
        if i <= 1400 or i >= 1880:
            contacts.append((i + 1, "baseball", "desk", "rigid", 1.27, 0.01))
        contacts.append((i + 1, "desk", "tissues", "rigid", 2.45, 0.01))
        if 100 <= i < 200:
            contacts.append((i + 1, "baseball", "right_middle_DIP_Link", "soft", 0.6, 1.4))
        if 700 <= i < 1240:
            contacts.append((i + 1, "left_middle_DIP_Link", "baseball", "soft", 0.3, 0.8))
        if 1340 <= i < 1940:
            for finger in DIGITS:
                contacts.append((i + 1, "left_" + finger + "_DIP_Link", "baseball", "soft", 1, 2))
    return {
        "poses": poses,
        "velocities": velocity,
        "links": links,
        "names": names,
        "contacts": contacts,
        "masses": MASSES,
        "materials": np.array(MATERIALS)[:, None],
        "plan_ticks": n // SUBSTEPS,
        "steps": n,
    }


class TestPass(unittest.TestCase):
    def test_complete(self):
        result = verify(**fixture())
        self.assertAlmostEqual(result["free_mm"], 249.5)
        self.assertAlmostEqual(result["release_mm_s"], 240)
        self.assertAlmostEqual(result["rolling_ratio"], 1.0)
        self.assertAlmostEqual(result["peak_lift_mm"], 75)
        self.assertEqual(result["min_pad_count"], 5)
        self.assertEqual(result["safety"]["robot_links_reporting"], 66)

    def test_short_roll(self):
        f = fixture()
        f["contacts"].append((451, "right_middle_DIP_Link", "baseball", "soft", 0.2, 0.4))
        with self.assertRaisesRegex(RuntimeError, "150 mm"):
            verify(**f)

    def test_release_speed(self):
        for speed in (179.9, 900.1):
            f = fixture()
            f["velocities"][200, 0] = -speed / 1000
            with self.subTest(speed=speed), self.assertRaisesRegex(RuntimeError, "speed"):
                verify(**f)

    def test_sliding_or_vertical_spin(self):
        for axis in ("none", "z"):
            f = fixture()
            if axis == "none":
                f["poses"][:, 0, 3:] = [0, 0, 0, 1]
            else:
                f["poses"][:, 0, [4, 5]] = f["poses"][:, 0, [5, 4]]
            with self.subTest(axis=axis), self.assertRaisesRegex(RuntimeError, "rotation"):
                verify(**f)

    def test_no_missing_support(self):
        f = fixture()
        f["contacts"] = [c for c in f["contacts"] if c[0] != 420]
        with self.assertRaisesRegex(RuntimeError, "left desk"):
            verify(**f)

    def test_no_blocking(self):
        for other in ("baseball", "right_hand_base_link", "left_thumb_DIP_Link"):
            f = fixture()
            f["contacts"].append((699, other, "tissues", "rigid", 0.001, 0))
            with self.subTest(other=other), self.assertRaisesRegex(RuntimeError, "tissues"):
                verify(**f)

    def test_overshoot(self):
        f = fixture()
        f["poses"][750:1250, 0, 0] -= 0.096 * np.sin(np.linspace(0, np.pi, 500)) ** 2
        with self.assertRaisesRegex(RuntimeError, "Overshoot"):
            verify(**f)

    def test_no_stop(self):
        f = fixture()
        f["poses"][900:1200, 0, 1] += 0.012 * np.sin(np.linspace(0, np.pi, 300)) ** 2
        with self.assertRaisesRegex(RuntimeError, "brake"):
            verify(**f)

    def test_no_pickup(self):
        f = fixture()
        f["poses"][:, 0, 2] = ORIGIN[2] + RADIUS / 1000
        with self.assertRaisesRegex(RuntimeError, "lift"):
            verify(**f)

    def test_no_opposing_pad(self):
        f = fixture()
        f["contacts"] = [c for c in f["contacts"] if c[1] != "left_thumb_DIP_Link"]
        with self.assertRaisesRegex(RuntimeError, "grasp"):
            verify(**f)

    def test_not_released(self):
        f = fixture()
        f["contacts"].append((2400, "baseball", "left_index_DIP_Link", "soft", 0.2, 1.3))
        with self.assertRaisesRegex(RuntimeError, "settled"):
            verify(**f)

    def test_underhand_push_catch_or_grasp(self):
        for side, t in [("right", 125), ("left", 730), ("left", 1530)]:
            f = fixture()
            f["links"][t, f["names"].index(side + "_hand_base_link"), 3:] = Rotation.from_euler(
                "y", -1
            ).as_quat()
            with (
                self.subTest(side=side, t=t),
                self.assertRaisesRegex(RuntimeError, "Palm turned up"),
            ):
                verify(**f)

    def test_early_or_late_hand(self):
        f = fixture()
        f["links"][400, f["names"].index("left_hand_base_link"), 0] += 0.02
        with self.assertRaisesRegex(RuntimeError, "not waiting"):
            verify(**f)
        f = fixture()
        f["links"][:, f["names"].index("right_hand_base_link"), 0] = 0.2
        with self.assertRaisesRegex(RuntimeError, "push and withdraw"):
            verify(**f)

    def test_safety(self):
        for a, b, d, reason in [
            ("Link5_R", "base_link", 0.01, "self-collision"),
            ("left_hand_base_link", "desk", 0.05, "table"),
            ("desk", "baseball", 0.51, "penetration"),
            ("guide", "baseball", 0.0, "Unexpected baseball"),
        ]:
            f = fixture()
            f["contacts"].append((350, a, b, "rigid", 1.0, d))
            with self.subTest(reason=reason), self.assertRaisesRegex(RuntimeError, reason):
                verify(**f)

    def test_tabletop_limits(self):
        f = fixture()
        f["links"][9, f["names"].index("Link4_L"), 2] = 1.271
        with self.assertRaisesRegex(RuntimeError, "Elbow"):
            verify(**f)
        f = fixture()
        f["names"].pop()
        with self.assertRaisesRegex(RuntimeError, "robot links"):
            verify(**f)


class TestTactile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = verify(**fixture())
        cls.regions = {s: [d + "_tip" for d in DIGITS] + ["palm"] * 446 for s in SIDES}

    def setUp(self):
        self.samples = []
        for i in range(1, 301):
            step = i * SUBSTEPS
            row = {"tick": i, "sensor_ticks": [i, i], "step": step, "matrix_error": 0.0}
            for side in SIDES:
                n = 0
                if side == "right" and 100 < step <= 200:
                    n = 2
                if side == "left":
                    if 700 < step <= 1240:
                        n = 1
                    elif 1340 < step <= 1940:
                        n = 5
                row[side] = {
                    "targets": ["/World/Objects/baseball"],
                    "depth_mm": [0.8] * n + [0.0] * (5 - n),
                    "marker_mm": [0.1] * n + [0.0] * (5 - n),
                    "pressure": [0.4] * n + [0.0] * (451 - n),
                }
            self.samples.append(row)

    def check(self):
        return verify_mt(self.samples, self.regions, self.result, len(self.samples))

    def test_dual_target(self):
        self.assertEqual(self.check()["min_lift_fingers"], 5)
        self.samples[49]["right"]["targets"] = ["/World/Objects/tissues"]
        with self.assertRaisesRegex(RuntimeError, "target"):
            self.check()

    def test_lag(self):
        self.samples[85]["sensor_ticks"][1] -= 1
        with self.assertRaisesRegex(RuntimeError, "sync"):
            self.check()

    def test_free_roll_requires_quiet_hands(self):
        for side in SIDES:
            for key in ("pressure", "depth_mm", "marker_mm"):
                self.samples[37][side][key][0] = 0.01
                with (
                    self.subTest(side=side, key=key),
                    self.assertRaisesRegex(RuntimeError, "free roll"),
                ):
                    self.check()
                self.samples[37][side][key][0] = 0.0

    def test_missing_lift_fingers(self):
        self.samples[209]["left"]["pressure"][:3] = [0] * 3
        with self.assertRaisesRegex(RuntimeError, "three active"):
            self.check()

    def test_missing_stop_depth(self):
        self.samples[130]["left"]["depth_mm"] = [0] * 5
        with self.assertRaisesRegex(RuntimeError, "brake MT"):
            self.check()

    def test_missing_launch_pressure(self):
        for row in self.samples:
            row["right"]["pressure"] = [0] * 451
        with self.assertRaisesRegex(RuntimeError, "push MT"):
            self.check()


class TestAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.display = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
        cls.physics = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))

    def test_viewer(self):
        self.assertIs(TASKS[TASK], RollAndCatch)
        self.assertEqual(RollAndCatch.robot, "tabletop_revotron")
        self.assertEqual(PAIRS["Baseball"], ("baseball", "baseball"))
        scene = Usd.Stage.Open(str(MODELS.parent / "scenes" / (TASK + ".usda")))
        for name in ("Overview", "Detail", "Serve", "Catch", "Grip", "Ready"):
            self.assertTrue(scene.GetPrimAtPath("/World/" + name).IsA(UsdGeom.Camera))

    def test_scans(self):
        expected = [
            (8363, 16384, "4441bf4cc4a0836ce90fa0509f8fe9fb6af7bfab6d4ccb4bd9bcd7f842512237"),
            (20635, 37702, "f2ed7b7754c923db61320f30a257fe5d8b92293b2ead973c964922ec5b58cc48"),
        ]
        for name, (points, faces, digest) in zip(BODIES, expected, strict=True):
            scan = self.display.GetPrimAtPath("/World/Objects/" + name + "/scan")
            self.assertEqual(len(scan.GetAttribute("points").Get()), points)
            self.assertEqual(len(scan.GetAttribute("primvars:st").Get()), points)
            self.assertEqual(len(scan.GetAttribute("faceVertexCounts").Get()), faces)
            tex = self.display.GetPrimAtPath("/World/Looks/" + name + "/Atlas")
            file = tex.GetAttribute("inputs:file").Get()
            self.assertEqual(file.path, f"../textures/{TASK}_{name}.png")
            self.assertEqual(hashlib.sha256((MODELS / file.path).read_bytes()).hexdigest(), digest)

    def test_only_two_free_bodies(self):
        roots = {p.GetName() for p in self.physics.GetPseudoRoot().GetChildren()}
        self.assertEqual(roots, {"Objects", "Table", "Baseball", "Tissues"})
        objects = self.physics.GetPrimAtPath("/Objects")
        self.assertEqual({p.GetName() for p in objects.GetChildren()}, set(BODIES))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in self.physics.Traverse()))
        for name, mass, friction in zip(BODIES, MASSES, MATERIALS, strict=True):
            body = objects.GetChild(name)
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertFalse(body.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), mass)
            (shape,) = body.GetChildren()
            self.assertTrue(shape.HasAPI(UsdPhysics.CollisionAPI))
            self.assertAlmostEqual(
                shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
            )
            self.assertEqual(shape.GetAttribute("physxCollision:restOffset").Get(), 0)
            (target,) = shape.GetRelationship("material:binding:physics").GetTargets()
            mat = self.physics.GetPrimAtPath(target)
            props = [
                mat.GetAttribute("physics:" + k).Get()
                for k in ("staticFriction", "dynamicFriction", "restitution")
            ]
            np.testing.assert_allclose(props, friction)
            view = self.display.GetPrimAtPath("/World/Objects/" + name)
            np.testing.assert_allclose(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(view).GetLocalTransformation(),
            )
            points = np.asarray(view.GetChild("scan").GetAttribute("points").Get())
            if name == "baseball":
                self.assertTrue(shape.IsA(UsdGeom.Sphere))
                radius = shape.GetAttribute("radius").Get() * 1000
                self.assertAlmostEqual(radius, RADIUS)
                self.assertLess(np.max(abs(np.ptp(points, axis=0) * 500 - radius)), 0.5)
                self.assertAlmostEqual(
                    np.linalg.norm(points * 1000, axis=1).mean(), radius, places=4
                )
            else:
                self.assertEqual(shape.GetAttribute("physics:approximation").Get(), "convexHull")
                np.testing.assert_array_equal(points, shape.GetAttribute("points").Get())
