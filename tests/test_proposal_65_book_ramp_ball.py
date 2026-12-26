"""Book ramp regression tests with independent motion, load and fingertip observations."""

import unittest
from functools import partial
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, BookRampBall
from revobench.tabletop import verify_book_ramp as vr
from revobench.tabletop.book_ramp import plan


def fixture():
    """A level pickup, two-point landing and a rolling solid sphere."""
    step = np.arange(1, vr.N + 1)
    t = step / 8
    pos = np.zeros((vr.N, 4, 3))
    pos[:, :, :2] = vr.START
    pos[:, :, 2] = [12.5, 45, 17.5, 21.5]
    rot = np.tile(np.eye(3), (vr.N, 4, 1, 1))
    move = np.clip((t - 270) / 140, 0, 1)
    pos[:, 0] += move[:, None] * [57, 208, 66.4]
    pos[:, 0, 2] += 55 * np.sin(np.pi * move)
    rot[:, 0] = Rotation.from_euler("y", -17.5 * move, degrees=True).as_matrix()

    release = 814 * 8
    leave = release + 194
    landed = leave + 36
    time = np.clip(step - release, 0, leave - release) / vr.RATE
    distance = 40 * time + 1050 * time**2
    speed = 40 + 2100 * time
    along = rot[-1, 0, :, 0]
    normal = rot[-1, 0, :, 2]
    top = pos[-1, 0] + 80 * along + 34 * normal
    rise = np.clip((t - 648) / (814 - 648), 0, 1)
    pos[:, 3] += rise[:, None] * (top - pos[0, 3])
    pos[:, 3, 2] += 50 * np.sin(np.pi * rise)
    pos[:, 3] -= distance[:, None] * along
    pos[:, 3] += np.clip((step - leave) / 36, 0, 1)[:, None] * ([-204, 530, 34] - pos[-1, 3])
    rot[:, 3] = Rotation.from_euler("y", -distance / vr.RADIUS).as_matrix()
    velocity = np.zeros((vr.N, 6))
    run = slice(release - 1, leave)
    velocity[run, :3] = -speed[run, None] * along / 1000
    velocity[run, 4] = -speed[run] / vr.RADIUS

    pairs, events = [], []

    def add(a, b, active, force, point, below="scan", kind="rigid"):
        index = len(pairs)
        pairs.append((a, b, kind, "scan", below))
        rows = np.zeros((active.sum(), 10))
        rows[:, 0] = step[active]
        rows[:, 1:4] = [index, force, 0.01 if kind == "rigid" else 2]
        rows[:, 6] = 1
        rows[:, 7:] = vr.ORIGIN + np.broadcast_to(point, (vr.N, 3))[active] / 1000
        events.append(rows)

    weights = np.array(vr.MASSES) * 9.81
    for j, end in enumerate((270, vr.TICKS, vr.TICKS, 648)):
        add(vr.BODIES[j], "desk", t <= end, weights[j], [*vr.START[j], 0])
    add("ramp", "can", t >= 410, weights[0] * 0.55, [50, 530, 89.5])
    add("ramp", "tray", t >= 410, weights[0] * 0.45, [-127, 530, 34.5], "entry")
    add("golf", "ramp", (step >= release) & (step <= leave), 0.42, pos[:, 3] - vr.RADIUS * normal)
    add("golf", "tray", step >= landed, weights[3], [-204, 530, 12.5], "floor")
    for j, (start, end) in enumerate(((226, 470), (627, 814))):
        for finger in ("thumb", "middle", "ring"):
            link = f"{vr.SIDES[j]}_{finger}_DIP_Link"
            offset = (-1 if finger == "thumb" else 1) * (vr.RADIUS if j else 54)
            point = pos[:, 3 if j else 0] + [0, offset, 0]
            add(link, vr.TARGETS[j], (t >= start) & (t <= end), 0.6, point, kind="soft")
    rows = np.vstack(events)
    quats = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat().reshape(vr.N, 4, 4)
    hands = np.zeros((vr.N, 2, 7))
    hands[:, :, :3] = vr.ORIGIN + (pos[:, [0, 3]] + [0, -90, 120]) / 1000
    hands[release:, 1, :3] = hands[release - 1, 1, :3]
    hands[:, :, 3:] = Rotation.from_euler("y", 90, degrees=True).as_quat()
    return {
        "task": vr.TASK,
        "rate_hz": vr.RATE,
        "body_order": vr.BODIES,
        "steps": step,
        "ticks": vr.TICKS,
        "plan_ticks": vr.TICKS,
        "robot_links": sorted(vr.expected_links()),
        "masses_kg": vr.MASSES,
        "materials": vr.MATERIALS,
        "hand_materials": [[0.95, 0.85, -280], [0.95, 0.85, 0]],
        "pairs": pairs,
        "contacts": rows[np.argsort(rows[:, 0])],
        "ball_velocity": velocity,
        "poses_m_xyzw": np.concatenate((vr.ORIGIN + pos / 1000, quats), axis=2),
        "hands_m_xyzw": hands,
        "elbow_m": np.full((vr.N, 2), 1.1),
        "home_rad": np.zeros((2, 28)),
        "joints_rad": np.zeros((vr.N, 2, 28)),
    }


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()
        cls.pos, cls.rot = vr.measure(cls.data["poses_m_xyzw"])
        cls.load, cls.touch, cls.pads, _ = vr.contacts(
            cls.data, vr.expected_links(), cls.pos, cls.rot
        )
        cls.intervals = vr.check_grasps(cls.touch, cls.pads)
        cls.velocity = cls.data["ball_velocity"]

    def test_complete_run(self):
        metrics = vr.verify(self.data)
        self.assertAlmostEqual(metrics["ramp_deg"][0], 17.5)
        self.assertAlmostEqual(metrics["free_travel_mm"], metrics["rolled_arc_mm"])
        self.assertEqual(metrics["settle_s"], 2)

    def test_not_hand_built(self):
        for body in (0, 1):
            touch = self.touch.copy()
            touch[:, body] = False
            with self.assertRaisesRegex(RuntimeError, "Missing grasp"):
                vr.check_grasps(touch, self.pads)
        rot = self.rot.copy()
        rot[:400, 0] = rot[-1, 0]
        with self.assertRaisesRegex(RuntimeError, "flat on desk"):
            vr.check_ramp(self.pos, rot, self.load, self.intervals)

    def test_static_palm_with_claimed_contacts(self):
        for j in range(2):
            hands = self.data["hands_m_xyzw"].copy()
            hands[:, j, :3] = hands[0, j, :3]
            with self.assertRaisesRegex(RuntimeError, "did not travel"):
                vr.verify(dict(self.data, hands_m_xyzw=hands))

    def test_ramp_limits_and_collapse(self):
        for angle in (9.99, 35.01):
            rot = self.rot.copy()
            rot[6600, 0] = Rotation.from_euler("y", -angle, degrees=True).as_matrix()
            with self.assertRaisesRegex(RuntimeError, "10-35"):
                vr.check_ramp(self.pos, rot, self.load, self.intervals)
        for body in range(3):
            pos = self.pos.copy()
            pos[-50:, body, 2] -= 4
            with self.assertRaisesRegex(RuntimeError, "collapsed"):
                vr.check_ramp(pos, self.rot, self.load, self.intervals)

    def test_support_lost_for_one_substep(self):
        for pair in (("ramp", "can"), ("ramp", "tray"), ("can", "desk"), ("tray", "desk")):
            load = self.load.copy()
            load[pair] = load[pair].copy()
            load[pair][6640] = 0
            with self.assertRaisesRegex(RuntimeError, "support"):
                vr.check_ramp(self.pos, self.rot, load, self.intervals)

    def test_wrong_support_or_grasp_surface(self):
        for index in (4, 5, 8):
            rows = self.data["contacts"].copy()
            rows[rows[:, 1] == index, 7:] = vr.ORIGIN
            with self.assertRaises(RuntimeError):
                vr.verify(dict(self.data, contacts=rows))

    def test_touching_again_or_pushing(self):
        for step in (6680, vr.N):
            touch = self.touch.copy()
            touch[step - 1, 1] = True
            with self.assertRaisesRegex(RuntimeError, "recontact"):
                vr.check_grasps(touch, self.pads)
        v = self.velocity.copy()
        v[self.intervals[1][1], 0] = -0.25
        with self.assertRaisesRegex(RuntimeError, "pushing"):
            vr.check_roll(self.pos, self.rot, v, self.load, self.intervals[1])

    def test_no_sliding_or_skipping(self):
        rot = self.rot.copy()
        rot[:, 3] = np.eye(3)
        with self.assertRaisesRegex(RuntimeError, "slid"):
            vr.check_roll(self.pos, rot, self.velocity, self.load, self.intervals[1])
        load = self.load.copy()
        load["golf", "ramp"] = load["golf", "ramp"].copy()
        load["golf", "ramp"][6600] = 0
        with self.assertRaisesRegex(RuntimeError, "continuous"):
            vr.check_roll(self.pos, self.rot, self.velocity, load, self.intervals[1])

    def test_miss_escape_and_short_rest(self):
        floor = self.load["golf", "tray"]
        with self.assertRaisesRegex(RuntimeError, "in tray"):
            vr.check_rest(self.pos, self.rot, self.velocity, np.zeros_like(floor))
        pos = self.pos.copy()
        pos[7100, 3, 0] += 160
        with self.assertRaisesRegex(RuntimeError, "outside tray"):
            vr.check_rest(pos, self.rot, self.velocity, floor)
        short = slice(1 - vr.HOLD, None)
        with self.assertRaisesRegex(RuntimeError, "two seconds"):
            vr.check_rest(self.pos[short], self.rot[short], self.velocity[short], floor[short])
        v = self.velocity.copy()
        v[-vr.HOLD, 3] = 2
        with self.assertRaisesRegex(RuntimeError, "not at rest"):
            vr.check_rest(self.pos, self.rot, v, floor)

    def test_underhand_and_missing_contacts(self):
        for j, (first, last) in enumerate(vr.WORK):
            hands = self.data["hands_m_xyzw"].copy()
            hands[first * 8, j, 3:] = Rotation.from_euler("y", -90, degrees=True).as_quat()
            with self.assertRaisesRegex(RuntimeError, "Palm turned up"):
                vr.verify(dict(self.data, hands_m_xyzw=hands))
            pads = self.pads.copy()
            pads[last * 8 - 1, j, 2] = 0
            with self.assertRaisesRegex(RuntimeError, "opposing"):
                vr.check_grasps(self.touch, pads)

    def test_full_reporting_and_rigid_budget(self):
        with self.assertRaisesRegex(RuntimeError, "reporting"):
            vr.verify(dict(self.data, robot_links=self.data["robot_links"][:-1]))
        rows = self.data["contacts"].copy()
        rows[0, 3] = 0.501
        with self.assertRaisesRegex(RuntimeError, "penetration"):
            vr.verify(dict(self.data, contacts=rows))
        with self.assertRaisesRegex(RuntimeError, "Elbow"):
            vr.verify(dict(self.data, elbow_m=np.full((vr.N, 2), 1.271)))


class Tactile(unittest.TestCase):
    def test_same_digit_same_step(self):
        for rate in (30, 60):
            t = np.arange(60 // rate, vr.TICKS + 1, 60 // rate)
            steps = np.repeat((t * 8)[:, None], 2, axis=1)
            depth = np.zeros((len(t), 2, 5))
            for i, (a, b) in enumerate(vr.WORK):
                depth[(a <= t) & (t <= b), i, :3] = 2
            pressure = depth * 0.2

            check = partial(vr.verify_mt, t, depth, pressure, rate=rate, sensor_steps=steps)

            result = check()
            self.assertEqual(result["left"]["min_digits"], 3)
            self.assertEqual(result["right"]["min_digits"], 3)
            for i, (a, b) in enumerate(vr.WORK):
                k = np.searchsorted(t, a)
                for field in (depth, pressure):
                    field[k, i, [2, 4]] = field[k, i, [4, 2]]
                    with self.assertRaisesRegex(RuntimeError, "multi-finger"):
                        check()
                    field[k, i, [2, 4]] = field[k, i, [4, 2]]
                steps[k, i] -= 8
                with self.assertRaisesRegex(RuntimeError, "sync"):
                    check()
                steps[k, i] += 8
            with self.assertRaisesRegex(RuntimeError, "shifted"):
                vr.verify_mt(t[1:], depth[1:], pressure[1:], rate=rate, sensor_steps=steps[1:])


class Assets(unittest.TestCase):
    def test_native_scene_and_drives(self):
        self.assertIs(TASKS[vr.TASK], BookRampBall)
        self.assertEqual(PAIRS[BookRampBall.target], vr.TARGETS)
        scene = Usd.Stage.Open(str(vr.MODELS.parent / "scenes" / (vr.TASK + ".usda")))
        for camera in ("Overview", "Profile", "Build", "Crest", "Landing"):
            self.assertTrue(scene.GetPrimAtPath("/World/" + camera).IsA(UsdGeom.Camera))
        stage = Usd.Stage.Open(str(vr.MODELS / (vr.TASK + "_motion.usdc")))
        prim = stage.GetDefaultPrim()
        self.assertEqual(
            {attr.GetName() for attr in prim.GetAuthoredAttributes()}, {"jointTargetsRad", "tickHz"}
        )
        cmd = np.array(prim.GetAttribute("jointTargetsRad").Get()).reshape(-1, 2, 28)
        bounds = np.tile([-np.pi, np.pi], (2, 28, 1))
        track = plan(SimpleNamespace(home=cmd[0], bounds=bounds))
        self.assertEqual(len(track), vr.TICKS)
        self.assertEqual({p[0] for p in track}, {label for _, label in vr.PHASES})
        self.assertTrue((np.ptp(cmd[:, :, :7], axis=0).max(1) > 1).all())

    def test_unassisted_scan_geometry(self):
        stage = Usd.Stage.Open(str(vr.MODELS / (vr.TASK + "_physics.usdc")))
        visual = Usd.Stage.Open(str(vr.MODELS / (vr.TASK + ".usdc")))
        self.assertEqual(
            {p.GetName() for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)},
            set(vr.BODIES) | {"Table"},
        )
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse()))
        for i, name in enumerate(vr.BODIES):
            obj = stage.GetPrimAtPath("/Objects/" + name)
            model = visual.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(obj.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(obj.GetAttribute("physics:kinematicEnabled").Get())
            self.assertFalse(obj.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertAlmostEqual(obj.GetAttribute("physics:mass").Get(), vr.MASSES[i])
            self.assertEqual(obj.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(obj.GetAttribute("physxContactReport:threshold").Get(), 0)
            with Image.open(vr.MODELS.parent / "textures" / f"{vr.TASK}_{name}.png") as image:
                image.verify()
            parts = {"entry", "far", "north", "south", "floor"} if name == "tray" else {"scan"}
            self.assertEqual({child.GetName() for child in model.GetChildren()}, parts)
            expected = parts if name != "golf" else {"sphere"}
            self.assertEqual({child.GetName() for child in obj.GetChildren()}, expected)
            self.assertEqual(len(list(Usd.PrimRange(obj))), len(expected) + 1)
            for part in obj.GetChildren():
                self.assertTrue(part.HasAPI(UsdPhysics.CollisionAPI))
                self.assertAlmostEqual(
                    part.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(part.GetAttribute("physxCollision:restOffset").Get(), 0)
                if name == "golf":
                    self.assertTrue(part.IsA(UsdGeom.Sphere))
                    self.assertAlmostEqual(part.GetAttribute("radius").Get(), vr.RADIUS / 1000)
                    points = np.array(model.GetChild("scan").GetAttribute("points").Get())
                    self.assertLess(
                        abs(np.linalg.norm(points, axis=1) * 1000 - vr.RADIUS).max(), 0.4
                    )
                else:
                    self.assertEqual(part.GetAttribute("physics:approximation").Get(), "convexHull")
                    visible = model.GetChild(part.GetName())
                    self.assertTrue(visible.IsA(UsdGeom.Mesh))
                    self.assertTrue(visible.GetAttribute("primvars:st").HasAuthoredValue())
                    for attr in ("points", "faceVertexIndices"):
                        np.testing.assert_array_equal(
                            part.GetAttribute(attr).Get(), visible.GetAttribute(attr).Get()
                        )
                    self.assertGreater(len(part.GetAttribute("points").Get()), 5000)


if __name__ == "__main__":
    unittest.main()
