"""Asset invariants, controlled counterexamples and raw MT checks for the dice cup."""

import unittest
from types import SimpleNamespace

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, MeterDice
from revobench.tabletop.meter import plan
from revobench.tabletop.verify_meter import (
    BODIES,
    DICE,
    DIGITS,
    FLOOR,
    FRICTION,
    HZ,
    MASSES,
    MODELS,
    REST,
    RIM,
    SIDES,
    SIZE,
    START,
    SUBSTEPS,
    TABLE,
    TASK,
    expected_links,
    metering,
    verify,
    verify_mt,
)


class TestAssets(unittest.TestCase):
    def test_scene(self):
        self.assertIs(TASKS[TASK], MeterDice)
        self.assertEqual(PAIRS[MeterDice.target], ("measure", DICE))
        stage = Usd.Stage.Open(str(MODELS.parent / "scenes" / (TASK + ".usda")))
        for camera in ("Overview", "Pick", "Load", "Mouth", "Finish"):
            self.assertTrue(stage.GetPrimAtPath("/World/" + camera).IsA(UsdGeom.Camera))
        for name in BODIES:
            prim = stage.GetPrimAtPath("/World/Objects/" + name + "/scan")
            self.assertEqual(len(prim.GetAttribute("faceVertexCounts").Get()), 16384)
            self.assertTrue(prim.GetAttribute("primvars:st").Get())
            if name in DICE:
                points = np.array(prim.GetAttribute("points").Get())
                np.testing.assert_allclose(
                    np.ptp(points, axis=0) * 1000, SIZE, atol=1e-4
                )
        for item in ("die", "measure", "plate"):
            tex = stage.GetPrimAtPath("/World/Looks/" + item + "/Color")
            self.assertTrue(tex.GetAttribute("inputs:file").Get().resolvedPath)

    def test_free_objects_open_cup_and_dish(self):
        stage = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
        objects = stage.GetPrimAtPath("/Objects").GetChildren()
        self.assertEqual([p.GetName() for p in objects], list(BODIES))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse()))
        for body, mass, count in zip(objects, MASSES, [65, 1, 1, 1, 65], strict=True):
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertFalse(body.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), mass)
            self.assertEqual(
                body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0
            )
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertEqual(len(body.GetChildren()), count)
            for mesh in body.GetChildren():
                self.assertTrue(mesh.HasAPI(UsdPhysics.CollisionAPI))
                self.assertEqual(
                    mesh.GetAttribute("physics:approximation").Get(), "convexHull"
                )
                self.assertAlmostEqual(
                    mesh.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(
                    mesh.GetAttribute("physxCollision:restOffset").Get(), 0
                )
                if body.GetName() != "measure":
                    continue
                p = np.asarray(mesh.GetAttribute("points").Get()) * 1000
                self.assertLess(np.linalg.norm(p[:, :2], axis=1).max(), 33)
                self.assertLessEqual(p[:, 2].max(), RIM + 1e-4)
                if mesh.GetName() == "base":
                    self.assertAlmostEqual(p[:, 2].max(), FLOOR, places=4)
                else:
                    # No hull may span the cavity. Project the whole sector
                    # onto its outward radius, including the chord between ends.
                    direction = p[:, :2].mean(0)
                    direction /= np.linalg.norm(direction)
                    self.assertGreater((p[:, :2] @ direction).min(), 25)

    def test_drive_track(self):
        s = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
        p = s.GetDefaultPrim()
        self.assertEqual([p], list(s.Traverse()))
        self.assertEqual(
            {a.GetName() for a in p.GetAuthoredAttributes()},
            {"jointTargetsRad", "phases", "ticks"},
        )
        q = np.array(p.GetAttribute("jointTargetsRad").Get()).reshape(-1, 2, 28)
        robot = SimpleNamespace(home=q[0], bounds=np.tile([-np.pi, np.pi], (2, 28, 1)))
        self.assertEqual(len(plan(robot)), len(q))
        np.testing.assert_allclose(q[-121:], np.broadcast_to(q[0], (121, 2, 28)))
        robot.bounds[0, 0, 1] = 0
        with self.assertRaisesRegex(RuntimeError, "Joint limit"):
            plan(robot)


def fixture():
    """Synthetic 480 Hz signals to isolate one acceptance condition at a time."""
    count = 6000
    frame = np.arange(count)
    names = sorted(expected_links())
    links = np.zeros((count, len(names), 7))
    links[:, :, 6] = 1
    for side in "LR":
        links[:, names.index("Link4_" + side), 2] = 1.05
    pos = np.tile(START, (count, 1, 1))
    pos[:, 0, 0] = np.interp(frame, [2680, 2850, 4420, 4590], [-95, -10, -10, -95])
    pos[:, 0, 2] = np.interp(frame, [2550, 2680, 4590, 4720], [0, 100, 100, 0])
    tilt = np.interp(
        frame,
        [2860, 3090, 3220, 3310, 3510, 3610, 3680, 3760, 3960, 4050, 4130, 4410],
        [0, 105, 105, 85, 85, 105, 105, 85, 85, 110, 110, 0],
    )
    cup = Rotation.from_euler("y", tilt, degrees=True)
    left = links[:, names.index("left_hand_base_link")]
    right = links[:, names.index("right_hand_base_link")]
    left[:, :3] = [-0.4, 0.32, 1.1]
    right[:, :3] = [0.4, 0.32, 1.1]
    left[:, 3:] = (cup * Rotation.from_euler("x", -90, degrees=True)).as_quat()
    right[:, 3:] = Rotation.from_euler("y", 90, degrees=True).as_quat()
    contacts = []

    def touch(first, last, a, b, load, part="mesh"):
        kind = "soft" if "_DIP_" in a else "rigid"
        contacts.extend(
            (k + 1, a, b, kind, load, 0.1, "mesh", part, 0, 0, 0.9, 0, 0, 1)
            for k in range(first, last)
        )

    touch(0, count, "plate", "desk", 3.8)
    touch(0, 2550, "measure", "desk", 0.72)
    touch(4720, count, "measure", "desk", 0.37)
    for finger in DIGITS[:3]:
        touch(2460, 4770, "left_" + finger + "_DIP_Link", "measure", 1)
    for i, name in enumerate(DICE):
        t = 240 + 720 * i
        out = 4100 - 450 * i
        touch(0, t, name, "desk", 0.12)
        for finger in DIGITS[:3]:
            touch(t, t + 450, "right_" + finger + "_DIP_Link", name, 0.6)
        if i:
            touch(t + 510, out - 60, name, DICE[i - 1], 0.12)
        else:
            touch(t + 510, out - 60, name, "measure", 0.3, "base")
        touch(out + 75, count, name, "plate", 0.12)
        die = pos[:, i + 1]
        z = FLOOR + SIZE * (i + 0.5)
        for j in range(2):
            die[:, j] = np.interp(
                frame, [t + 60, t + 370], [START[i + 1, j], START[0, j]]
            )
        die[:, 2] = np.interp(
            frame, [t, t + 60, t + 450, t + 510], [START[i + 1, 2], 110, 110, z]
        )
        local = np.zeros((count, 3))
        local[:, 2] = np.interp(
            frame, [out - 60, out, out + 8], [z, RIM + 0.01, RIM + 8]
        )
        span = slice(t + 510, out + 8)
        die[span] = pos[span, 0] + cup.apply(local)[span]
        rest = [90 + i * 27, 490, 15]
        die[out + 8 : out + 75] = np.linspace(die[out + 7], rest, 67)
        die[out + 75 :] = rest
    poses = np.zeros((count, 5, 7))
    poses[:, :, :3] = (pos + [0, 0, TABLE]) / 1000
    poses[:, :, 6] = 1
    poses[:, 0, 3:] = cup.as_quat()
    return {
        "poses": poses,
        "links": links,
        "names": names,
        "contacts": contacts,
        "masses": MASSES,
        "materials": [[[*m, 0]] for m in FRICTION],
        "plan_ticks": count // SUBSTEPS,
        "steps": count,
    }


class TestMeter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = fixture()

    def test_load_pour_return(self):
        result = verify(**self.trace)
        self.assertEqual(result["exit_order"], list(reversed(DICE)))
        np.testing.assert_allclose(result["gap_s"], [450 / HZ] * 2)
        self.assertEqual(result["rest_s"], 2)

    def reject(self, message, **updates):
        with self.assertRaisesRegex(RuntimeError, message):
            verify(**(self.trace | updates))

    def test_no_weight_path_to_floor(self):
        self.reject(
            "no support path",
            contacts=[r for r in self.trace["contacts"] if r[7] != "base"],
        )

    def test_skipped_loading(self):
        self.reject(
            "Missing pickup",
            contacts=[
                r
                for r in self.trace["contacts"]
                if not (r[2] == "two" and r[3] == "soft")
            ],
        )

    def test_incomplete_loading_before_cup_grasp(self):
        poses = self.trace["poses"].copy()
        # A third die balanced at the mouth must not count as fully loaded,
        # even with the original grip and load reports.
        poses[2240:2470, 3, 2] += 0.016 * np.sin(np.linspace(0, np.pi, 230))
        self.reject("Not all three dice inside cup", poses=poses)

    def test_rigid_penetration(self):
        contacts = list(self.trace["contacts"])
        sample = list(contacts[0])
        sample[5] = 0.51
        contacts[0] = tuple(sample)
        self.reject("Rigid penetration", contacts=contacts)

    def test_lost_grasp_force(self):
        for name, first in (("two", 1100), ("measure", 3800)):
            self.reject(
                "Lost thumb or opposing fingertip",
                contacts=[
                    r
                    for r in self.trace["contacts"]
                    if not (
                        r[2] == name
                        and "_middle_" in r[1]
                        and first < r[0] < first + 24
                    )
                ],
            )

    def test_touching_die_during_pour(self):
        contacts = list(self.trace["contacts"])
        for hand in SIDES:
            row = (
                3201,
                hand + "_index_DIP_Link",
                "one",
                "soft",
                0.01,
                0.1,
                "pad",
                "die",
                0,
                0,
                0.89,
                0,
                1,
                0,
            )
            self.reject("touched dice|Wrong hand", contacts=contacts + [row])

    def test_reaching_in_without_contact(self):
        links = self.trace["links"].copy()
        links[2800, self.trace["names"].index("right_middle_DIP_Link"), :3] = [
            -0.01,
            0.48,
            1.0,
        ]
        self.reject("Finger reached", links=links)

    def test_exits_and_wrist(self):
        angle = np.full(800, 87.0)
        angle[[40, 365, 690]] = 106
        for events in ([40, 40, 690], [40, 40 + 143, 690], [40, 690]):
            with self.assertRaises(RuntimeError):
                metering(events, angle, angle)
        for cup, wrist in [(angle, angle * 0 + 106), (angle * 0 + 106, angle)]:
            with self.assertRaisesRegex(RuntimeError, "recovery"):
                metering([40, 365, 690], cup, wrist)
        short = np.full(800, 106.0)
        short[50:241] = 87
        with self.assertRaisesRegex(RuntimeError, "pause"):
            metering([40, 365, 690], angle, short)

    def test_dice_escape_or_move(self):
        p = self.trace["poses"].copy()
        p[-300:, 1, 0] += np.linspace(0, 0.2, 300)
        self.reject("escaped plate", poses=p)
        p = self.trace["poses"].copy()
        p[-REST, 2, 1] += 0.001
        self.reject("not still", poses=p)

    def test_cup_not_returned_upright(self):
        p = self.trace["poses"].copy()
        p[-REST - 1 :, 0, 3:] = Rotation.from_euler("y", 5, degrees=True).as_quat()
        self.reject("Cup not upright", poses=p)

    def test_not_released_for_full_two_seconds(self):
        c = (
            self.trace["steps"] - REST,
            "left_thumb_DIP_Link",
            "measure",
            "soft",
            0.03,
            0.1,
            "pad",
            "wall",
            0,
            0,
            0.87,
            0,
            1,
            0,
        )
        self.reject(
            "Cup handling sequence|Not released", contacts=self.trace["contacts"] + [c]
        )

    def test_palm_up_and_elbow(self):
        links = self.trace["links"].copy()
        links[331, self.trace["names"].index("right_hand_base_link"), 3:] = (
            Rotation.from_euler("y", -90, degrees=True).as_quat()
        )
        self.reject("Palm turned up", links=links)
        links = self.trace["links"].copy()
        links[4110, self.trace["names"].index("Link4_L"), 2] = 1.28
        self.reject("Elbow", links=links)

    def test_broken_trace(self):
        self.reject("Incomplete", steps=self.trace["steps"] - 1)
        self.reject("Missing link", names=self.trace["names"][:-1])


class TestMT(unittest.TestCase):
    def setUp(self):
        self.regions = {s: [d + "_tip" for d in DIGITS] + ["palm"] * 446 for s in SIDES}
        self.result = {
            "grip_ticks": {
                "one": [1, 3],
                "two": [4, 6],
                "three": [7, 9],
                "measure": [10, 12],
            }
        }
        self.samples = []
        for t in range(1, 14):
            row = {
                "tick": t,
                "step": SUBSTEPS * t,
                "matrix_error": 0,
                "surface_error_mm": 0,
            }
            for side, names in zip(SIDES, [("measure",), DICE], strict=True):
                active = t <= 9 if side == "right" else 10 <= t <= 12
                values = [0.8] * 3 if active else [0.0] * 3
                row[side] = {
                    "targets": ["/World/Objects/" + n for n in names],
                    "depth_mm": values + [0, 0],
                    "pressure": values + [0] * 448,
                }
            self.samples.append(row)

    def check(self):
        return verify_mt(self.samples, self.regions, self.result, len(self.samples))

    def test_positive_and_shifted_read(self):
        self.assertEqual(self.check()["frame_offset"], 0)
        self.samples[5]["step"] += SUBSTEPS
        with self.assertRaisesRegex(RuntimeError, "sync"):
            self.check()

    def test_missing_finger(self):
        for index, side in [(1, "right"), (10, "left")]:
            for channel in ["depth_mm", "pressure"]:
                self.samples[index][side][channel][2] = 0
                with self.assertRaisesRegex(RuntimeError, "multi-finger"):
                    self.check()
                self.samples[index][side][channel][2] = 0.8

    def test_wrong_target(self):
        self.samples[4]["right"]["targets"].pop()
        with self.assertRaisesRegex(RuntimeError, "target"):
            self.check()
