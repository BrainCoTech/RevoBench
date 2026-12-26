"""Independent observations for the safe handover and corruption checks."""

import unittest

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, UtensilHandover
from revobench.tabletop.verify_handover import (
    BODIES,
    DIGITS,
    MASSES,
    MATERIALS,
    MODELS,
    ORIGIN,
    PHASES,
    RATE,
    REST,
    SIDES,
    TASK,
    TRAY_XY,
    check_rest,
    expected_links,
    geometry,
    verify,
    verify_mt,
)


def observations():
    """An analytic trajectory with different timing from the packaged commands."""
    ticks = PHASES[-1][0]
    n = ticks * 8
    steps = np.arange(1, n + 1)
    names = sorted(expected_links())
    bodies = np.zeros((n, 2, 7))
    bodies[:, 1, :3] = ORIGIN + np.array([*TRAY_XY, 21]) * 0.001
    bodies[:, 1, 6] = 1
    x = np.interp(steps, [750, 1450, 2150, 3050], [140, 0, 0, -205])
    z = np.interp(steps, [600, 1100, 2900, 3400], [10, 95, 95, 25.27])
    turn = Rotation.from_euler("z", np.interp(steps, [750, 1450], [-10, 0]), degrees=True)
    bodies[:, 0, :3] = (
        ORIGIN + np.column_stack((x, np.interp(steps, [750, 1450], [396, 483]), z)) * 0.001
    )
    bodies[:, 0, 3:] = turn.as_quat()
    links = np.zeros((n, 66, 7), np.float32)
    links[:, :, 6] = 1
    pairs, rows = [], []

    def add(pair, active, force, direction, location):
        ids = np.flatnonzero(active)
        normal = np.broadcast_to(direction, (n, 3))[ids]
        data = np.zeros((len(ids), 13))
        data[:, 0] = steps[ids]
        data[:, 1] = len(pairs)
        data[:, 2] = force
        data[:, 4:7] = normal
        data[:, 7:10] = location[ids]
        data[:, 10:13] = normal * force / RATE
        pairs.append(pair)
        rows.append(data)

    floor = bodies[:, 0, :3] - [0, 0, 0.01]
    add(("knife", "desk", "rigid", "grip", "top"), steps <= 600, 0.6, [0, 0, 1], floor)
    add(("tray", "knife", "rigid", "floor", "grip"), steps >= 3400, 0.6, [0, 0, -1], floor)
    add(
        ("tray", "desk", "rigid", "floor", "top"),
        steps > 0,
        5.3,
        [0, 0, 1],
        bodies[:, 1, :3] - [0, 0, 0.021],
    )
    for i, side in enumerate(SIDES):
        links[:, names.index("Link4_" + side[0].upper()), 2] = 1.06
        palm = links[:, names.index(side + "_hand_base_link")]
        palm[:, 3:] = Rotation.from_matrix([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).as_quat()
        active = (
            ((steps >= 1650) & (steps <= 3550)) if not i else ((steps >= 430) & (steps <= 2050))
        )
        for j, digit in enumerate(DIGITS[:3]):
            link = f"{side}_{digit}_DIP_Link"
            sign = 1 if j else -1
            point = bodies[:, 0, :3] + turn.apply(
                [(i * 2 - 1) * (0.04 + 0.01 * j), sign * 0.009, 0]
            )
            normal = turn.apply([0, sign, 0])
            links[:, names.index(link), :3] = point + normal * 0.02
            add((link, "knife", "soft", "pad", "grip"), active, 0.8, normal, point)
    return {
        "task": TASK,
        "rate_hz": RATE,
        "steps": steps,
        "plan_ticks": ticks,
        "ticks": ticks,
        "robot_links": names,
        "body_order": BODIES,
        "masses_kg": MASSES,
        "materials": [(*x, 0) for x in MATERIALS.values()],
        "pairs": pairs,
        "contacts": np.concatenate(rows),
        "poses_m_xyzw": bodies,
        "link_poses_m_xyzw": links,
        "joints_rad": np.zeros((n, 2, 28)),
        "home_rad": np.zeros((2, 28)),
    }


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.good = observations()

    def setUp(self):
        self.data = {
            **self.good,
            "contacts": self.good["contacts"].copy(),
            "pairs": self.good["pairs"].copy(),
        }
        self.c = self.data["contacts"]

    def reject(self, pattern):
        with self.assertRaisesRegex(RuntimeError, pattern):
            verify(self.data)

    def test_measured_transfer_without_labels(self):
        report = verify(self.data)
        self.assertAlmostEqual(report["overlap_s"], 400 / RATE)
        self.assertEqual(report["blade_contacts"], 0)
        self.assertEqual(report["settle_s"], 2.0)

    def test_blade_in_either_order_and_on_any_link(self):
        for first, second, a, b in [
            ("Link6_R", "knife", "arm", "blade"),
            ("knife", "left_index_DIP_Link", "blade", "pad"),
        ]:
            with self.subTest(first=first):
                self.data["pairs"][3] = (first, second, "rigid", a, b)
                self.reject("blade")

    def test_false_handle_label(self):
        self.c[self.c[:, 1] == 3, 7] += 0.19
        self.reject("Outside handle")

    def test_missing_normal_impulse(self):
        self.c[self.c[:, 1] == 3, 10:] = 0
        self.reject("impulse")

    def test_tensile_impulse_is_not_load(self):
        self.c[self.c[:, 1] == 3, 10:] *= -1
        self.reject("impulse")

    def test_no_opposition(self):
        ids = self.c[:, 1] == 3
        self.c[ids, 4:7] *= -1
        self.c[ids, 10:13] *= -1
        self.reject("opposition")

    def test_gap_one_substep(self):
        self.data["contacts"] = self.c[~((self.c[:, 0] == 2345) & (self.c[:, 1] == 4))]
        self.reject("Unsupported")

    def test_receiver_too_late(self):
        self.data["contacts"] = self.c[
            ~((self.c[:, 0] <= 2050) & (self.c[:, 1] >= 3) & (self.c[:, 1] < 6))
        ]
        self.reject("order")

    def test_zero_force_overlap_still_counts_as_contact(self):
        self.c[0, 0] = 1900
        self.c[0, 2:4] = (0, 0.0001)
        self.c[0, 10:] = 0
        self.reject("Return to desk")

    def test_bounce_after_release(self):
        self.data["contacts"] = self.c[~((self.c[:, 0] == 3570) & (self.c[:, 1] == 1))]
        self.reject("Interrupted tray")

    def test_single_step_support_loss(self):
        self.data["contacts"] = self.c[
            ~((self.c[:, 0] == len(self.data["steps"]) - 300) & (self.c[:, 1] == 1))
        ]
        self.reject("Interrupted tray")

    def test_contact_during_handover(self):
        self.c[0, 0] = 1900
        self.reject("Return to desk")

    def test_missing_substep_or_link(self):
        self.data["steps"] = self.good["steps"][:-1]
        self.reject("Incomplete physics")
        self.data["steps"] = self.good["steps"]
        self.data["robot_links"] = self.good["robot_links"][:-1]
        self.reject("Incomplete RevoTron")

    def test_self_contact_and_table(self):
        for other, error in [("Link5_R", "self-collision"), ("desk", "hit the table")]:
            self.data["pairs"][2] = ("Link4_L", other, "rigid", "arm", "shape")
            self.reject(error)

    def test_rigid_depth(self):
        self.c[0, 3] = 0.501
        self.reject("Rigid penetration")

    def test_elbow_and_palm(self):
        for side in SIDES:
            state = self.data["link_poses_m_xyzw"] = self.good["link_poses_m_xyzw"].copy()
            elbow = self.data["robot_links"].index("Link4_" + side[0].upper())
            state[1900, elbow, 2] = 1.271
            self.reject("Elbow")
            state[1900, elbow, 2] = 1.06
            palm = self.data["robot_links"].index(side + "_hand_base_link")
            state[1900, palm, 3:] = Rotation.from_euler("y", -90, degrees=True).as_quat()
            self.reject("Palm turned up")

    def test_not_withdrawn(self):
        self.data["joints_rad"] = self.good["joints_rad"].copy()
        self.data["joints_rad"][-REST, 0, 0] = 0.15
        self.reject("not withdrawn")


class BasinTests(unittest.TestCase):
    def setUp(self):
        self.pos = np.tile([[-47, 0, 4.27], [0, 0, 0]], (REST, 1, 1)).astype(float)
        self.rot = np.tile(np.eye(3), (REST, 2, 1, 1))

    def check(self):
        return check_rest(
            self.pos,
            self.rot,
            np.tile([0, 0.6, 5.3], (REST, 1)),
            np.zeros((REST, 2), bool),
            np.zeros((REST, 2, 28)),
            np.zeros((2, 28)),
        )

    def test_end_overhang(self):
        self.pos[:, 0, 0] += 9
        with self.assertRaisesRegex(RuntimeError, "outside basin"):
            self.check()

    def test_wrong_direction(self):
        self.pos[:, 0, 0] = 47
        self.rot[:, 0] = Rotation.from_euler("z", 180, degrees=True).as_matrix()
        with self.assertRaisesRegex(RuntimeError, "Tip"):
            self.check()

    def test_transient_drift_and_spin(self):
        self.pos[30, 0, 1] = 0.501
        with self.assertRaisesRegex(RuntimeError, "drift"):
            self.check()
        self.pos[30, 0, 1] = 0
        self.rot[300, 0] = Rotation.from_euler("z", 0.2, degrees=True).as_matrix()
        with self.assertRaisesRegex(RuntimeError, "drift"):
            self.check()


class SensorTests(unittest.TestCase):
    def setUp(self):
        self.regions = {s: [d + "_tip" for d in DIGITS] + ["palm"] * 446 for s in SIDES}
        self.samples = []
        for tick in range(1, 7):
            row = {"tick": tick, "step": tick * 8, "matrix_error": 0}
            for side in SIDES:
                on = float(tick < 6)
                row[side] = {
                    "targets": ["/World/Objects/knife"],
                    "depth_mm": [on] * 3 + [0, 0],
                    "pressure": [on] * 3 + [0] * 448,
                }
            self.samples.append(row)
        self.result = {"steps": 48, "grip_steps": {"left": [24, 40], "right": [8, 32]}}

    def check(self):
        return verify_mt(self.samples, self.regions, self.result, 6)

    def test_same_three_fingers_required(self):
        self.assertEqual(self.check()["overlap_frames"], 2)
        self.samples[2]["left"]["pressure"][:4] = [0, 1, 1, 1]
        with self.assertRaisesRegex(RuntimeError, "three-finger"):
            self.check()

    def test_exact_threshold(self):
        self.samples[3]["right"]["depth_mm"][1] = 0.15
        with self.assertRaisesRegex(RuntimeError, "three-finger"):
            self.check()

    def test_frame_lag(self):
        self.samples[2]["step"] -= 8
        with self.assertRaisesRegex(RuntimeError, "sync"):
            self.check()


class AssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.visual = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
        cls.physical = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))

    def test_registration(self):
        self.assertIs(TASKS[TASK], UtensilHandover)
        self.assertEqual(PAIRS[UtensilHandover.target], ("knife", "knife"))
        self.assertEqual(UtensilHandover.robot, "tabletop_revotron")

    def test_dynamic_bodies_only(self):
        objects = self.physical.GetPrimAtPath("/Objects")
        self.assertEqual([b.GetName() for b in objects.GetChildren()], list(BODIES))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in self.physical.Traverse()))
        for obj, mass in zip(objects.GetChildren(), MASSES, strict=True):
            self.assertTrue(obj.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(obj.GetAttribute("physics:kinematicEnabled").Get())
            self.assertFalse(obj.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertEqual(obj.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertAlmostEqual(obj.GetAttribute("physics:mass").Get(), mass)

    def test_collision_identity_and_friction(self):
        knife, tray = geometry()
        self.assertEqual(set(knife), {"butt", "heel_band", "grip", "band", "ferrule", "blade"})
        self.assertEqual(set(tray), {"floor", "north", "south", "entry", "far"})
        self.assertAlmostEqual(np.ptp(np.vstack(list(knife.values()))[:, 0]), 260, places=4)
        self.assertTrue(np.allclose(np.ptp(knife["grip"], axis=0), [147, 18, 20]))
        for body in BODIES:
            path = "/Objects/" + body
            visual = self.visual.GetPrimAtPath("/World" + path)
            physical = self.physical.GetPrimAtPath(path)
            self.assertEqual(visual.GetChildrenNames(), physical.GetChildrenNames())
            for child in physical.GetChildren():
                name = child.GetName()
                self.assertTrue(child.IsA(UsdGeom.Mesh))
                self.assertTrue(child.HasAPI(UsdPhysics.CollisionAPI))
                for attr in ("points", "faceVertexCounts", "faceVertexIndices"):
                    self.assertEqual(
                        child.GetAttribute(attr).Get(),
                        visual.GetChild(name).GetAttribute(attr).Get(),
                    )
                self.assertEqual(child.GetAttribute("physics:approximation").Get(), "convexHull")
                self.assertAlmostEqual(
                    child.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(child.GetAttribute("physxCollision:restOffset").Get(), 0)
                mat = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial("physics")[0]
                key = "Tray" if body == "tray" else "Steel" if name == "blade" else "Rosewood"
                for attr, value in zip(
                    ("staticFriction", "dynamicFriction"), MATERIALS[key], strict=True
                ):
                    self.assertAlmostEqual(
                        mat.GetPrim().GetAttribute("physics:" + attr).Get(), value
                    )

    def test_scan_and_motion(self):
        tray = self.visual.GetPrimAtPath("/World/Objects/tray")
        self.assertEqual(
            sum(len(m.GetAttribute("faceVertexCounts").Get()) for m in tray.GetChildren()), 60000
        )
        stage = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
        self.assertEqual(len(list(stage.Traverse())), 1)
        commands = stage.GetDefaultPrim()
        self.assertEqual(commands.GetAttribute("tickHz").Get(), 60)
        q = np.asarray(commands.GetAttribute("jointTargetsRad").Get()).reshape(-1, 56)
        self.assertEqual(len(q), PHASES[-1][0])
        self.assertTrue(np.allclose(q[-121:], q[0]))
        self.assertLess(np.max(abs(np.diff(q, axis=0))) * 60, 2)
