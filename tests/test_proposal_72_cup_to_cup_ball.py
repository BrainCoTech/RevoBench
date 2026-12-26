"""Independent 480 Hz transfer observations, sensor failures and packaged scans."""

import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, CupToCup
from revobench.tabletop.cup_to_cup_motion import PHASES, plan
from revobench.tabletop.verify_cup_to_cup import (
    BALL,
    BODIES,
    DESK,
    DIGITS,
    FLOOR,
    HEIGHT,
    HZ,
    INSIDE,
    MASSES,
    MODELS,
    OUTSIDE,
    RADIUS,
    RIM,
    SIDES,
    START,
    SUBSTEPS,
    TASK,
    reporting_names,
    rim_gap,
    verify,
    verify_mt,
)


def example(gap=58):
    """Short analytic test fixture independent of the shipped drive references."""
    n = 2560
    t = np.arange(n)
    raised = np.interp(t, [280, 520, 1240, 1480], [0, 1, 1, 0])
    raised = raised**2 * (3 - 2 * raised)
    tipped = np.interp(t, [520, 900, 1120, 1240], [0, 1, 1, 0])
    turn = Rotation.from_euler("y", 105 * tipped, degrees=True)
    matrices = turn.as_matrix()
    pos = np.tile(START, (n, 1, 1))
    pos[:, :2, 2] = raised[:, None] * [172, 60]
    pos[:, 1, 0] -= 125 * raised
    aligned = np.array([65 - 43, 0, 60 + HEIGHT[1] + gap]) - HEIGHT[0] * matrices[950, :, 2]
    pos[:, 0] += tipped[:, None] * (aligned - [-190, 0, 172])
    travel = np.interp(t, [950, 1040], [0, HEIGHT[0] + 0.1 - FLOOR[0] - RADIUS])
    offset = np.column_stack((12 * tipped, np.zeros(n), FLOOR[0] + RADIUS + travel))
    pos[:, 2] = pos[:, 0] + turn.apply(offset)
    entry = pos[1080, 1] + [-6, 0, HEIGHT[1] - 0.1]
    pos[1040:1081, 2] = np.linspace(pos[1040, 2], entry, 41)
    pos[1080:1111, 2] = np.linspace(entry, pos[1110, 1] + [0, 0, FLOOR[1] + RADIUS], 31)
    pos[1110:, 2] = pos[1110:, 1] + [0, 0, FLOOR[1] + RADIUS]
    poses = np.zeros((n, 3, 7))
    poses[:, :, :3] = DESK + pos * 0.001
    poses[:, :, 6] = 1
    poses[:, 0, 3:] = turn.as_quat()
    poses[:, 2, 3:] = (turn * Rotation.from_euler("y", travel / RADIUS)).as_quat()

    names = sorted(reporting_names())
    links = np.zeros((n, 66, 7))
    links[:, :, 6] = 1
    contacts = []
    for i, side in enumerate(SIDES):
        links[:, names.index("Link4_" + side[0].upper()), 2] = 1.08
        hand = links[:, names.index(side + "_hand_base_link")]
        sign = 1 - 2 * i
        hand[:, :3] = [-0.41 * sign, 0.36, 1.09]
        cup = turn if not i else Rotation.from_quat(poses[:, 1, 3:])
        side_grip = Rotation.from_matrix([[sign, 0, 0], [0, 0, 1], [0, -sign, 0]])
        hand[:, 3:] = (cup * side_grip).as_quat()
        hand[250:1501, :3] = (
            DESK + (pos[250:1501, i] + cup[250:1501].apply([-100 * sign, -90, 70])) * 0.001
        )
        for j, digit in enumerate(DIGITS[:3]):
            offset = -1 if j == 0 else 1
            location = DESK + (pos[:, i] + cup.apply([0, offset * 36, [47, 62, 37][j]])) * 0.001
            slot = f"{side}_{digit}_DIP_Link"
            links[:, names.index(slot), :3] = location + cup.apply([0, 0.018 * offset, 0])
            contacts.extend(
                (k + 1, slot, BODIES[i], "soft", 0.65, 1, *location[k])
                for k in range(250, 1501)
            )
        contacts.extend(
            (k + 1, "desk", BODIES[i], "rigid", 0.8, 0, 0, 0, DESK[2])
            for k in t[(t <= 280) | (t >= 1480)]
        )

    for k in range(n):
        if k <= 1040:
            point = [0, 0, FLOOR[0]] if k <= 950 else [34, 0, offset_z(k)]
            xyz = DESK + (pos[k, 0] + matrices[k] @ point) * 0.001
            contacts.append((k + 1, "golf", "source", "rigid", 0.45, 0.04, *xyz))
        if k >= 1110:
            xyz = DESK + (pos[k, 1] + [0, 0, FLOOR[1]]) * 0.001
            contacts.append((k + 1, "receiver", "golf", "rigid", 0.45, 0.05, *xyz))
    return {
        "poses": poses,
        "links": links,
        "names": names,
        "contacts": contacts,
        "masses": MASSES,
        "materials": [[INSIDE, OUTSIDE], [INSIDE, OUTSIDE], [BALL]],
        "plan_ticks": n // SUBSTEPS,
        "steps": n,
    }


def offset_z(k):
    return np.interp(k, [950, 1040], [FLOOR[0] + RADIUS, HEIGHT[0]])


class TestTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.good = example()

    def setUp(self):
        self.trace = {
            **self.good,
            "poses": self.good["poses"].copy(),
            "links": self.good["links"].copy(),
            "contacts": self.good["contacts"].copy(),
        }

    def reject(self, pattern):
        with self.assertRaisesRegex(RuntimeError, pattern):
            verify(**self.trace)

    def test_pour(self):
        report = verify(**self.trace)
        self.assertEqual(report["exit_step"], 1041)
        self.assertEqual(report["receive_step"], 1081)
        self.assertLess(report["rim_gap_mm"], 30)
        self.assertEqual(report["min_loaded_digits"], [3, 3])
        self.assertEqual(report["rest_s"], 2)

    def test_ball_never_hits_links_or_table(self):
        for actor in ("left_thumb_DIP_Link", "Link5_R", "desk"):
            with self.subTest(actor=actor):
                self.trace["contacts"].append((1055, actor, "golf", "rigid", 0.1, 0, 0, 0, 0))
                self.reject("Golf ball hit")
                self.trace["contacts"].pop()

    def test_held_by_both_hands_every_substep(self):
        self.trace["contacts"] = [
            c
            for c in self.trace["contacts"]
            if not (c[0] == 1055 and c[1] == "right_middle_DIP_Link")
        ]
        self.reject("Lost airborne grasp")

    def test_unloading_still_requires_grip(self):
        # At take-off a final zero-impulse overlap can follow the last
        # loaded support. It cannot excuse an interrupted grasp.
        self.trace["contacts"].append((282, "receiver", "desk", "rigid", 0, 0.0001, 0, 0, 0))
        self.assertEqual(verify(**self.trace)["air_steps"]["right"][0], 282)
        self.trace["contacts"] = [
            c
            for c in self.trace["contacts"]
            if not (c[0] == 282 and c[1] == "right_thumb_DIP_Link")
        ]
        self.reject("Lost airborne grasp")

    def test_receiver_touched_desk(self):
        self.trace["contacts"].append((1055, "receiver", "desk", "rigid", 0.1, 0, 0, 0, 0))
        self.reject("two lifted cups")

    def test_rim_distance(self):
        pos = np.array([[0.0, 0.0, 0.0], [RIM.sum() + 30, 0, HEIGHT[0] - HEIGHT[1]]])
        self.assertAlmostEqual(rim_gap(pos, np.array([np.eye(3)] * 2)), 30)
        self.trace = example(76)
        self.reject("Rim distance")

    def test_rigid_penetration(self):
        self.trace["contacts"].append((1060, "golf", "source", "rigid", 1, 0.501, 0, 0, 0))
        self.reject("Rigid penetration")

    def test_cup_collision(self):
        self.trace["contacts"].append((1060, "source", "receiver", "rigid", 1, 1, 0, 0, 0))
        self.reject("Wrong grasp")

    def test_ball_through_wall_or_missing_from_receiver(self):
        self.trace["poses"][1250:1451, 2, 0] += np.sin(np.linspace(0, np.pi, 201)) * 0.018
        self.reject("crossed a wall")
        self.trace["poses"] = self.good["poses"].copy()
        self.trace["poses"][-200:, 2, 2] += np.linspace(0, 0.1, 200)
        self.reject("escaped the receiver")

    def test_did_not_roll(self):
        self.trace["poses"][:, 2, 3:] = self.trace["poses"][:, 0, 3:]
        self.reject("No roll")

    def test_short_rest(self):
        self.trace["contacts"] = [
            c for c in self.trace["contacts"] if not (c[0] == 1601 and "golf" in c)
        ]
        self.reject("two seconds")

    def test_moving_ball(self):
        self.trace["poses"][-950:-850, 2, 0] += np.sin(np.linspace(0, np.pi, 100)) * 0.002
        self.reject("still moving")

    def test_cup_not_upright(self):
        self.trace["poses"][-200:, 0, 3:] = Rotation.from_euler(
            "x", np.linspace(0, 12, 200), degrees=True
        ).as_quat()
        self.reject("below table|upright")

    def test_upturned_or_wrong_web(self):
        slot = self.trace["names"].index("left_hand_base_link")
        self.trace["links"][1035, slot, 3:] = Rotation.from_euler(
            "y", -90, degrees=True
        ).as_quat()
        self.reject("Palm turned up")
        self.trace["links"][1035, slot, 3:] = Rotation.from_euler(
            "x", -90, degrees=True
        ).as_quat()
        self.reject("Thumb web")

    def test_missing_reports(self):
        self.trace["names"] = self.trace["names"][:-1]
        self.reject("Incomplete")


class TestSensors(unittest.TestCase):
    def setUp(self):
        self.labels = {s: [d + "_tip" for d in DIGITS] + ["palm"] * 446 for s in SIDES}
        self.rows = []
        self.report = {"air_steps": {s: (10, 76) for s in SIDES}}
        for i in range(1, 12):
            row = {"tick": i, "step": i * SUBSTEPS, "matrix_error": 0.0}
            for side, name in zip(SIDES, BODIES[:2], strict=True):
                fingers = [0.8, 0.9, 0.75, 0, 0] if 2 <= i <= 9 else [0] * 5
                row[side] = {
                    "targets": ["/World/Objects/" + name],
                    "depth_mm": fingers.copy(),
                    "pressure": fingers + [0] * 446,
                }
            self.rows.append(row)

    def check(self):
        return verify_mt(self.rows, self.labels, self.report, len(self.rows))

    def test_simultaneous_grasp(self):
        self.assertEqual(self.check()["left"]["min_active"], 3)
        self.assertEqual(self.check()["right"]["grip_ticks"], [2, 9])

    def test_wrong_frame(self):
        self.rows[3]["step"] += 1
        with self.assertRaisesRegex(RuntimeError, "sync"):
            self.check()

    def test_missed_pose(self):
        self.rows[3]["matrix_error"] = 1e-4
        with self.assertRaisesRegex(RuntimeError, "sync"):
            self.check()

    def test_target_swap(self):
        self.rows[2]["right"]["targets"] = ["/World/Objects/source"]
        with self.assertRaisesRegex(RuntimeError, "wrong cup"):
            self.check()

    def test_missing_depth_or_pressure(self):
        for s in SIDES:
            for key in ("depth_mm", "pressure"):
                with self.subTest(side=s, channel=key):
                    values = self.rows[6][s][key]
                    values[1] = 0
                    with self.assertRaisesRegex(RuntimeError, "three-finger"):
                        self.check()
                    values[1] = 0.9


class TestPackage(unittest.TestCase):
    def test_registration_and_joint_only_motion(self):
        self.assertIs(TASKS[TASK], CupToCup)
        self.assertEqual(PAIRS[CupToCup.target], BODIES[:2])
        self.assertEqual(CupToCup.robot, "tabletop_revotron")
        self.assertEqual(len(reporting_names()), 66)
        motion = Usd.Stage.Open(str(MODELS / f"{TASK}_motion.usdc"))
        self.assertEqual([str(p.GetPath()) for p in motion.Traverse()], ["/Motion"])
        attrs = motion.GetDefaultPrim().GetAuthoredAttributes()
        self.assertEqual([a.GetName() for a in attrs], ["jointTargetsRad"])
        q = np.asarray(attrs[0].Get()).reshape(-1, 2, 28)
        robot = SimpleNamespace(home=q[-1], bounds=np.tile([-np.pi, np.pi], (2, 28, 1)))
        self.assertEqual(len(plan(robot)), PHASES[-1][0])
        self.assertGreaterEqual(PHASES[-1][0] - PHASES[-2][0], 2 * HZ // SUBSTEPS)

    def test_scans_and_open_shells(self):
        scene = Usd.Stage.Open(str(MODELS.parent / "scenes" / f"{TASK}.usda"))
        for camera in ("Overview", "Detail", "Profile", "Pour", "Finish"):
            self.assertTrue(scene.GetPrimAtPath("/World/" + camera).IsA(UsdGeom.Camera))
        physics = Usd.Stage.Open(str(MODELS / f"{TASK}_physics.usdc"))
        self.assertEqual(
            [p.GetName() for p in physics.GetPrimAtPath("/Objects").GetChildren()], list(BODIES)
        )
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in physics.Traverse()))
        for i, name in enumerate(BODIES):
            path = "/Objects/" + name
            body = physics.GetPrimAtPath(path)
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertFalse(body.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), MASSES[i])
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            origin = body.GetAttribute("xformOp:translate").Get()
            np.testing.assert_allclose(origin, DESK + START[i] * 0.001)
            visual = scene.GetPrimAtPath("/World" + path)
            np.testing.assert_allclose(
                np.asarray(visual.GetAttribute("xformOp:transform").Get())[3, :3], origin
            )
            scan = visual.GetChild("scan")
            self.assertEqual(len(scan.GetAttribute("faceVertexCounts").Get()), 16384)
            self.assertEqual(
                len(scan.GetAttribute("primvars:st").Get()),
                len(scan.GetAttribute("points").Get()),
            )
            with Image.open(MODELS.parent / "textures" / f"{TASK}_{name}.png") as image:
                self.assertEqual(image.size, (4096, 4096))
                image.verify()
            shapes = body.GetChildren()
            if i == 2:
                self.assertEqual(len(shapes), 1)
                self.assertTrue(shapes[0].IsA(UsdGeom.Sphere))
                self.assertAlmostEqual(shapes[0].GetAttribute("radius").Get() * 1000, RADIUS)
            else:
                expected = {"floor"} | {
                    f"{kind}_{k:02}" for k in range(32) for kind in ("wall", "lining", "rim")
                }
                self.assertEqual({s.GetName() for s in shapes}, expected)
            for shape in shapes:
                self.assertTrue(shape.GetAttribute("physics:collisionEnabled").Get())
                self.assertAlmostEqual(
                    shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(shape.GetAttribute("physxCollision:restOffset").Get(), 0)
                (binding,) = shape.GetRelationship("material:binding:physics").GetTargets()
                material = physics.GetPrimAtPath(binding)
                friction = [
                    material.GetAttribute("physics:" + key).Get()
                    for key in ("staticFriction", "dynamicFriction", "restitution")
                ]
                expected = (
                    BALL
                    if i == 2
                    else OUTSIDE
                    if shape.GetName().startswith("wall")
                    else INSIDE
                )
                np.testing.assert_allclose(friction, expected)
                if i == 2:
                    continue
                self.assertEqual(
                    shape.GetAttribute("physics:approximation").Get(), "convexHull"
                )
                v = np.asarray(shape.GetAttribute("points").Get()) * 1000
                if shape.GetName() == "floor":
                    if i == 0:
                        self.assertAlmostEqual(v[:, 2].max(), FLOOR[i], places=4)
                    else:
                        points = np.asarray(scan.GetAttribute("points").Get()) * 1000
                        center = points[np.linalg.norm(points[:, :2], axis=1) <= 20]
                        self.assertAlmostEqual(v[:, 2].max(), center[:, 2].max(), places=4)
                        self.assertLess(abs(v[:, 2].max() - FLOOR[i]), 0.5)
                else:
                    # A radial supporting plane must leave a complete axial passage.
                    axis = v[:, :2].mean(0)
                    self.assertGreater((v[:, :2] @ axis).min() / np.linalg.norm(axis), RADIUS)
                    self.assertLessEqual(np.linalg.norm(v[:, :2], axis=1).max(), RIM[i] + 0.01)


if __name__ == "__main__":
    unittest.main()
