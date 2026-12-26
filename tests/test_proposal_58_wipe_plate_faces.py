"""Regression tests for the two free scans, bilateral support, scrubbing and MT."""

import copy
import itertools
import unittest

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, WipeFaces
from revobench.tabletop import verify_faces as vf


class Assets(unittest.TestCase):
    def test_scans_match_collision_sectors(self):
        self.assertIs(TASKS[vf.TASK], WipeFaces)
        self.assertEqual(PAIRS[WipeFaces.target], vf.BODIES)
        self.assertEqual(len(vf.reporting_names()), 66)
        scene = vf.MODELS.parent / "scenes" / (vf.TASK + ".usda")
        visible = Usd.Stage.Open(str(scene))
        physical = Usd.Stage.Open(str(vf.MODELS / (vf.TASK + "_physics.usdc")))
        for stage, base in ((visible, "/World/Objects"), (physical, "/Objects")):
            self.assertEqual(set(stage.GetPrimAtPath(base).GetChildrenNames()), set(vf.BODIES))
        for i, name in enumerate(vf.BODIES):
            path = "/Objects/" + name
            body = physical.GetPrimAtPath(path)
            obj = visible.GetPrimAtPath("/World" + path)
            self.assertEqual(len(body.GetChildren()), (81, 1)[i])
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertFalse(body.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), vf.MASSES[i])
            self.assertEqual(body.GetChildrenNames(), obj.GetChildrenNames())
            count = 0
            for mesh in body.GetChildren():
                visual = obj.GetChild(mesh.GetName())
                self.assertTrue(visual.IsA(UsdGeom.Mesh))
                self.assertTrue(mesh.GetAttribute("physics:collisionEnabled").Get())
                self.assertEqual(mesh.GetAttribute("physics:approximation").Get(), "convexHull")
                self.assertAlmostEqual(
                    mesh.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(mesh.GetAttribute("physxCollision:restOffset").Get(), 0)
                for attr in ("points", "faceVertexIndices", "faceVertexCounts"):
                    np.testing.assert_array_equal(
                        visual.GetAttribute(attr).Get(), mesh.GetAttribute(attr).Get()
                    )
                count += len(mesh.GetAttribute("faceVertexCounts").Get())
            self.assertEqual(count, 16384)
        dish, pad = vf.geometry()[0]
        self.assertTrue(180 < np.ptp(dish[:, 0]) < 220)
        self.assertAlmostEqual(np.ptp(pad[:, 2]), 27.5, places=4)


class Wipe(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(640)
        self.pos = np.zeros((640, 3))
        self.pos[:, 0] = np.interp(self.t, [0, 320, 639], [37, -9, 37])
        self.points = self.pos.copy()
        self.points[:, 1] = 30

    def check(self, sign, mask):
        return vf.stroke(
            self.t[mask],
            np.ones(mask.sum()),
            sign * self.points[mask] * [1, sign, 1],
            self.pos * [sign, 1, 1],
            sign,
        )

    def test_three_disjoint_zones_each_way(self):
        for s in (1, -1):
            result = self.check(s, np.ones(640, bool))
            self.assertGreater(min(result["zone_steps"]), 20)
            np.testing.assert_allclose(result["loaded_travel_mm"], [46, 46])

    def test_every_missing_zone_fails_on_both_faces(self):
        for sign in (1, -1):
            for a, b in vf.ZONES:
                with self.subTest(sign=sign, zone=a), self.assertRaisesRegex(RuntimeError, "zone"):
                    self.check(sign, (self.points[:, 0] < a) | (self.points[:, 0] > b))

    def test_changing_manifold_without_wipe_and_one_way_pass_fail(self):
        with self.assertRaises(RuntimeError):
            self.check(1, self.t <= 320)
        self.pos[:] = 0
        with self.assertRaisesRegex(RuntimeError, "back-and-forth"):
            self.check(-1, self.t >= 0)

    def test_motion_without_load_does_not_count(self):
        with self.assertRaisesRegex(RuntimeError, "back-and-forth"):
            self.check(1, self.t % 2 == 0)

    def test_reversed_surface_normal(self):
        pos = np.zeros((8, 2, 3))
        pos[:, 1] = (12, 30, 2)
        rot = np.tile(np.eye(3), (8, 2, 1, 1))
        point = vf.DESK + pos[1, 1] / 1000
        with self.assertRaisesRegex(RuntimeError, "working surfaces"):
            vf.wipe_checks([(3, 0.5, *point, 0, 0, -1)], pos, rot, np.ones((8, 2)), [(1, 6)] * 2)


class Support(unittest.TestCase):
    def setUp(self):
        self.steps = 2900
        self.low = np.zeros((self.steps, 2))
        self.low[220:1660, 0] = self.low[190:1780, 1] = 90
        self.pos = np.zeros((self.steps, 2, 3))
        self.table = self.low == 0
        self.desk = self.table.astype(float)
        self.touch = ~self.table
        self.hold = self.touch.copy()

    def run_flight(self):
        return vf.flight(self.low, self.pos, self.desk, self.table, self.touch, self.hold)

    def test_continuous_airborne_grip(self):
        self.assertEqual(self.run_flight()[0], [(220, 1660), (190, 1780)])

    def test_one_substep_without_support(self):
        for i in (0, 1):
            self.hold[955, i] = False
            with self.assertRaisesRegex(RuntimeError, "Lost fingertip"):
                self.run_flight()
            self.hold[955, i] = True

    def test_one_substep_bumping_the_desk(self):
        self.table[944, 0] = True
        with self.assertRaisesRegex(RuntimeError, "strike"):
            self.run_flight()

    def test_hard_landing(self):
        self.pos[1660, 0, 2] = 5
        with self.assertRaisesRegex(RuntimeError, "Hard landing"):
            self.run_flight()

    def test_incomplete_rest(self):
        self.touch[-vf.REST - 1, 1] = True
        with self.assertRaisesRegex(RuntimeError, "two seconds"):
            self.run_flight()

    def test_unsettled_or_inverted_plate_and_reversed_hand(self):
        names = ["left_hand_base_link", "right_hand_base_link"]
        rot = np.tile(np.eye(3), (self.steps, 2, 1, 1))
        links = np.zeros((self.steps, 2, 7))
        links[:, :, 3:] = Rotation.from_euler("y", 65, degrees=True).as_quat()
        result = vf.final_state(links, names, self.pos, rot)
        self.assertEqual(result["settled_s"], 2)
        rot[-1, 0] = np.diag([1, -1, -1])
        with self.assertRaisesRegex(RuntimeError, "upright"):
            vf.final_state(links, names, self.pos, rot)
        rot[-1, 0] = np.eye(3)
        self.pos[-vf.REST, 0, 2] = 0.6
        with self.assertRaisesRegex(RuntimeError, "settled"):
            vf.final_state(links, names, self.pos, rot)
        self.pos[:] = 0
        for i in (0, 1):
            bad = links.copy()
            bad[850, i, 3:] = Rotation.from_euler("y", -30, degrees=True).as_quat()
            with self.assertRaisesRegex(RuntimeError, "Palm turned up"):
                vf.final_state(bad, names, self.pos, rot)


def example_trace():
    """Synthetic unit-test inputs in scan coordinates, independent of the controller."""
    n = 6400
    t = np.arange(n)
    pos = np.tile(vf.START, (n, 1, 1))
    pos[:, 0, 2] = np.interp(t, [200, 880, 4100, 4800], [0.2, 180, 180, 0.2])
    turn = np.interp(t, [1900, 2350, 3260, 3900], [0, 120, 120, 0])
    rot = np.empty((n, 2, 3, 3))
    rot[:, 0] = Rotation.from_euler("y", turn, degrees=True).as_matrix()
    times = [0, 180, 1200, 1799, 2150, 2500, 3099, 3500, 4800, 5100, n - 1]
    angles = np.interp(t, [0, 1200, 1799, 2500, 3099, 4800], [0, -20, -20, -80, -80, 0])
    yaw = np.interp(t, [0, 1200, 3099, 4800], [90, 0, 0, 90])
    rot[:, 1] = Rotation.from_euler("yz", np.c_[angles, yaw], degrees=True).as_matrix()
    contacts = []
    for start, sign in ((1200, 1), (2500, -1)):
        for j in range(start, start + 600):
            x = np.interp(j - start, [0, 300, 599], [38, -9, 38])
            point = pos[j, 0] + rot[j, 0] @ [sign * x, 30, 2.4 if sign == 1 else 0.8]
            pos[j, 1] = point - rot[j, 1] @ [-24, -31, 1]
            normal = sign * rot[j, 0, :, 2]
            contacts.append(
                (j + 1, "pad", "dish", "rigid", 0.4, 0.1, *(vf.DESK + point * 0.001), *normal)
            )
    pos[[2150, 3500], 1] = pos[2150, 0] + [225, 0, 120]
    pos[4800, 1, 2] = 75
    for a, b in itertools.pairwise(times):
        if a not in (1200, 2500):
            pos[a : b + 1, 1] = np.linspace(pos[a, 1], pos[b, 1], b - a + 1)

    names = sorted(vf.reporting_names())
    links = np.zeros((n, 66, 7))
    links[:, :, 6] = 1
    poses = np.empty((n, 2, 7))
    poses[:, :, :3] = vf.DESK + pos / 1000
    poses[:, :, 3:] = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat().reshape(n, 2, 4)
    grips = (
        ((-32, -88, 17), (-68, -73, 17), (-46, -70, 12)),
        ((-28, 0, 14), (28, -14, 14), (28, 12, 14)),
    )
    for i, (lift, land) in enumerate(((201, 4800), (181, 5100))):
        side, body = vf.SIDES[i], vf.BODIES[i]
        links[:, names.index(("Link4_L", "Link4_R")[i]), 2] = 1.1
        links[:, names.index(side + "_hand_base_link"), 3:] = Rotation.from_euler(
            "y", 65, degrees=True
        ).as_quat()
        for j in np.r_[0:lift, land:n]:
            contacts.append((j + 1, "desk", body, "rigid", 1, 0.1, *vf.DESK, 0, 0, 1))
        tree = vf.geometry()[1][i]
        for d, sample in enumerate(grips[i]):
            finger = f"{side}_{vf.DIGITS[d]}_DIP_Link"
            p = tree.data[tree.query(sample)[1]]
            points = poses[:, i, :3] + (rot[:, i] @ p) * 0.001
            axes = rot[:, i, :, 2] if not i else -rot[:, i, :, 0]
            direction = axes * (1 if d == 0 else -1)
            links[:, names.index(finger), :3] = points + direction * 0.025
            contacts.extend(
                (j + 1, finger, body, "soft", 1, 2, *points[j], *direction[j])
                for j in range(lift, land)
            )
    return {
        "steps": n,
        "plan_ticks": n // 8,
        "poses": poses,
        "links": links,
        "names": names,
        "contacts": contacts,
        "masses": vf.MASSES,
        "materials": [np.tile(m, (k, 1)) for k, m in zip((81, 1), vf.MATERIALS, strict=True)],
    }


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = example_trace()

    def test_complete_trace(self):
        report = vf.verify(**self.trace)
        self.assertAlmostEqual(report["max_tilt_deg"], 120)
        self.assertEqual(report["dish"]["min_fingers"], 3)
        self.assertEqual(report["safety"]["robot_links_reporting"], 66)

    def test_reject_one_inversion_step_without_thumb(self):
        filtered = [
            c
            for c in self.trace["contacts"]
            if not (c[0] == 2200 and c[1] == "left_thumb_DIP_Link")
        ]
        with self.assertRaisesRegex(RuntimeError, "Lost fingertip"):
            vf.verify(**dict(self.trace, contacts=filtered))

    def test_reject_missing_face(self):
        for t in (1201, 2501):
            filtered = [
                c
                for c in self.trace["contacts"]
                if not (t <= c[0] < t + 600 and c[1:3] == ("pad", "dish"))
            ]
            with self.assertRaisesRegex(RuntimeError, "Unexposed"):
                vf.verify(**dict(self.trace, contacts=filtered))

    def test_reject_hard_penetration_and_forbidden_robot_contacts(self):
        for a, b in (("pad", "dish"), ("Link4_R", "desk"), ("Link4_L", "Link4_R")):
            row = (2170, a, b, "rigid", 1, 0.51, *vf.DESK, 0, 0, 1)
            with self.assertRaisesRegex(RuntimeError, "penetration|hit the table|self-collision"):
                vf.verify(**dict(self.trace, contacts=[*self.trace["contacts"], row]))

    def test_reject_incomplete_evidence(self):
        for invalid in (
            {"names": self.trace["names"][:-1]},
            {"plan_ticks": 799},
            {"masses": [0.02, 0.045]},
        ):
            with self.assertRaises(RuntimeError):
                vf.verify(**dict(self.trace, **invalid))


class MT(unittest.TestCase):
    def setUp(self):
        self.regions = {side: [f + "_tip" for f in vf.DIGITS] + ["palm"] * 446 for side in vf.SIDES}
        self.air = {name: {"lift_step": 9, "land_step": 33} for name in vf.BODIES}
        self.rows = []
        for tick in range(1, 6):
            row = {"tick": tick, "step": tick * 8, "matrix_error": 0}
            for side, body in zip(vf.SIDES, vf.BODIES, strict=True):
                x = 0.9 if tick in (2, 3, 4) else 0
                row[side] = {
                    "targets": ["/World/Objects/" + body],
                    "depth_mm": [x] * 3 + [0, 0],
                    "pressure": [x] * 3 + [0] * 448,
                }
            self.rows.append(row)

    def test_aligned_readings(self):
        report = vf.verify_mt(self.rows, self.regions, self.air, 5)
        self.assertEqual(report["left"]["grip_ticks"], [2, 4])
        self.assertEqual(report["right"]["min_fingers"], 3)

    def test_missing_finger_or_pressure(self):
        for side in vf.SIDES:
            for field in ("depth_mm", "pressure"):
                rows = copy.deepcopy(self.rows)
                rows[2][side][field][2] = 0
                with self.assertRaisesRegex(RuntimeError, "three-finger"):
                    vf.verify_mt(rows, self.regions, self.air, 5)

    def test_wrong_target_or_alignment(self):
        for key, value in (("step", 23), ("tick", 4), ("matrix_error", 0.0001)):
            rows = copy.deepcopy(self.rows)
            rows[2][key] = value
            with self.assertRaisesRegex(RuntimeError, "sync"):
                vf.verify_mt(rows, self.regions, self.air, 5)
        self.rows[2]["right"]["targets"] = ["/World/Objects/dish"]
        with self.assertRaisesRegex(RuntimeError, "target"):
            vf.verify_mt(self.rows, self.regions, self.air, 5)
