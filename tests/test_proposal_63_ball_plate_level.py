"""Regression coverage for the free platter, rolling ball and bilateral carry."""

import copy
import unittest

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, LevelPlate
from revobench.tabletop import verify_level as vl


class Assets(unittest.TestCase):
    def test_stone_coaster_mass_frame(self):
        stage = Usd.Stage.Open(str(vl.MODELS / (vl.TASK + "_physics.usdc")))
        body = stage.GetPrimAtPath("/Objects/coaster")
        mesh = UsdGeom.Mesh(body.GetChild("scan"))
        stone = trimesh.Trimesh(
            np.asarray(mesh.GetPointsAttr().Get()),
            np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
        )
        self.assertTrue(stone.is_volume)
        api = UsdPhysics.MassAPI(body)
        stone.density = api.GetMassAttr().Get() / stone.volume
        self.assertTrue(2200 <= stone.density <= 2500)
        np.testing.assert_allclose(api.GetCenterOfMassAttr().Get(), stone.center_mass, atol=1e-8)
        q = api.GetPrincipalAxesAttr().Get()
        axes = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
        tensor = axes @ np.diag(api.GetDiagonalInertiaAttr().Get()) @ axes.T
        np.testing.assert_allclose(tensor, stone.moment_inertia, atol=1e-10)

    def test_registration_and_scans(self):
        self.assertIs(TASKS[vl.TASK], LevelPlate)
        self.assertEqual(PAIRS[LevelPlate.target], ("platter", "platter"))
        scene = vl.MODELS.parent / "scenes" / (vl.TASK + ".usda")
        visual = Usd.Stage.Open(str(scene))
        physical = Usd.Stage.Open(str(vl.MODELS / (vl.TASK + "_physics.usdc")))
        for stage, base in ((visual, "/World/Objects"), (physical, "/Objects")):
            self.assertEqual(set(stage.GetPrimAtPath(base).GetChildrenNames()), set(vl.BODIES))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in physical.Traverse()))
        for i, name in enumerate(vl.BODIES):
            path = "/Objects/" + name
            body = physical.GetPrimAtPath(path)
            obj = visual.GetPrimAtPath("/World" + path)
            self.assertEqual(body.GetChildrenNames(), obj.GetChildrenNames())
            self.assertEqual(len(body.GetChildren()), (81, 6, 1)[i])
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertFalse(body.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), vl.MASSES[i])
            for prop in ("angularDamping", "linearDamping"):
                self.assertFalse(
                    body.GetAttribute("physxRigidBody:" + prop).HasAuthoredValueOpinion()
                )
            np.testing.assert_allclose(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(obj).GetLocalTransformation(),
            )
            count = 0
            for part in body.GetChildren():
                rendered = obj.GetChild(part.GetName())
                self.assertTrue(rendered.IsA(UsdGeom.Mesh))
                self.assertTrue(part.GetAttribute("physics:collisionEnabled").Get())
                self.assertEqual(part.GetAttribute("physics:approximation").Get(), "convexHull")
                self.assertAlmostEqual(
                    part.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(part.GetAttribute("physxCollision:restOffset").Get(), 0)
                for attr in ("points", "faceVertexCounts", "faceVertexIndices"):
                    np.testing.assert_array_equal(
                        rendered.GetAttribute(attr).Get(), part.GetAttribute(attr).Get()
                    )
                count += len(part.GetAttribute("faceVertexCounts").Get())
            self.assertEqual(count, (16384, 16384, 17984)[i])
        plate, golf, coaster = vl.geometry()[0]
        np.testing.assert_allclose(np.ptp(plate, axis=0), [299.17, 300.27, 30.73], atol=0.01)
        np.testing.assert_allclose(np.ptp(golf, axis=0), [42.96, 43, 42.65], atol=0.01)
        np.testing.assert_allclose(np.ptp(coaster, axis=0), [109.79, 110, 6.78], atol=0.01)
        self.assertEqual(len(vl.reporting_names()), 66)


def example():
    """Synthetic poses and contacts at 480 Hz, independent of the controller."""
    n = 2560
    lift, land = 240, 1440
    times = np.arange(n)
    pos = np.tile(vl.START, (n, 1, 1))
    pos[:, :2, 1] += np.interp(times, [560, 1120], [0, 215])[:, None]
    pos[:, :2, 2] += np.interp(times, [lift, 560, 1120, land], [0, 50, 50, 0])[:, None]
    poses = np.zeros((n, 3, 7))
    poses[:, :, :3] = vl.DESK + pos / 1000
    poses[:, :, 6] = 1
    names = sorted(vl.reporting_names())
    links = np.zeros((n, 66, 7))
    links[:, :, 6] = 1
    contacts = []
    for t in times:
        if t < lift or t >= land:
            contacts.append((t + 1, "desk", "platter", "rigid", 5, 0, *vl.DESK, 0, 0, 1))
        contacts.append((t + 1, "coaster", "desk", "rigid", 0.3, 0, *vl.DESK, 0, 0, 1))
        pt = poses[t, 0, :3] + [0, 0, 0.004]
        contacts.append((t + 1, "golf", "platter", "rigid", 0.45, 0.05, *pt, 0, 0, 1))
    tree = vl.geometry()[1]
    for i, side in enumerate(vl.SIDES):
        links[:, names.index(("Link4_L", "Link4_R")[i]), 2] = 1.15
        palm = links[:, names.index(side + "_hand_base_link")]
        palm[:, :3] = [(2 * i - 1) * 0.4, 0.35, 1.10]
        palm[:, 3:] = Rotation.from_euler("y", 65, degrees=True).as_quat()
        for d, digit in enumerate(vl.DIGITS[:3]):
            link = f"{side}_{digit}_DIP_Link"
            p = [(2 * i - 1) * 136, (0, 38, -18)[d], 28 if d == 0 else 24]
            point = poses[:, 0, :3] + tree.data[tree.query(p)[1]] / 1000
            axis = np.array([0, 0, 1 if d == 0 else -1])
            links[:, names.index(link), :3] = point + axis * 0.02
            contacts.extend(
                (t + 1, link, "platter", "soft", 1, 0.7, *point[t], *axis)
                for t in range(lift, land)
            )
    return {
        "steps": n,
        "plan_ticks": n // vl.SUBSTEPS,
        "names": names,
        "poses": poses,
        "links": links,
        "contacts": contacts,
        "masses": vl.MASSES,
        "materials": [np.tile(m, (k, 1)) for k, m in zip((81, 6, 1), vl.MATERIALS, strict=True)],
    }


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr = example()

    def test_supported_translation(self):
        result = vl.verify(**self.tr)
        self.assertEqual(result["platter"]["min_fingers"], [3, 3])
        self.assertAlmostEqual(result["platter"]["travel_above_40mm"], 215)
        self.assertEqual(result["settled_s"], 2)

    def test_low_lift_short_carry_and_sliding_finish(self):
        for scale_z, scale_y, message in ((0.79, 1, "40 mm"), (1, 0.92, "200 mm")):
            p = self.tr["poses"].copy()
            p[:, :2, 1:3] = p[0, :2, 1:3] + (p[:, :2, 1:3] - p[0, :2, 1:3]) * [scale_y, scale_z]
            # Move the fixture's hand contact points along with the object.
            tr = self.move_grips(p)
            with self.assertRaisesRegex(RuntimeError, message):
                vl.verify(**tr)
        p = self.tr["poses"].copy()
        p[:, :2, 1] -= np.interp(np.arange(len(p)), [560, 1120, 1440], [0, 0.02, 0])[:, None]
        with self.assertRaisesRegex(RuntimeError, "200 mm"):
            vl.verify(**self.move_grips(p))

    def move_grips(self, p):
        delta = p[:, 0, :3] - self.tr["poses"][:, 0, :3]
        links = self.tr["links"].copy()
        links[:, :, :3] += delta[:, None]
        rows = [
            (*row[:6], *(row[6:9] + delta[row[0] - 1]), *row[9:]) if "platter" in row[1:3] else row
            for row in self.tr["contacts"]
        ]
        return dict(self.tr, poses=p, links=links, contacts=rows)

    def test_clearance_uses_the_lowest_vertex_of_a_tilted_plate(self):
        pos = np.tile(vl.START, (2, 1, 1))
        pos[:, 0, 2] = 40.1
        rot = np.tile(np.eye(3), (2, 3, 1, 1))
        rot[1, 0] = Rotation.from_euler("x", 2.5, degrees=True).as_matrix()
        flat, tilted = vl.lowest(pos, rot)
        self.assertGreater(flat, 40)
        self.assertLess(tilted, 40)

    def test_lost_support_and_unreturned_plate(self):
        for drop, message in (
            (lambda r: r[0] == 951 and "golf" in r, "Lost ball support"),
            (lambda r: r[0] > 1440 and r[1:3] == ("desk", "platter"), "Missing table support"),
            (lambda r: r[0] == 1480 and r[1:3] == ("desk", "platter"), "bounced"),
        ):
            rows = [r for r in self.tr["contacts"] if not drop(r)]
            with self.assertRaisesRegex(RuntimeError, message):
                vl.verify(**dict(self.tr, contacts=rows))

    def test_coaster_motion_before_final_hold(self):
        poses = self.tr["poses"].copy()
        poses[900, 2, 0] += 0.0006
        with self.assertRaisesRegex(RuntimeError, "Coaster moved"):
            vl.verify(**dict(self.tr, poses=poses))

    def test_exact_radius_boundary_and_overrun(self):
        pos = np.tile(vl.START, (6, 1, 1))
        rot = np.tile(np.eye(3), (6, 3, 1, 1))
        pos[1, 1, 0] += vl.EFFECTIVE_MM / 2
        self.assertEqual(vl.balance(pos, rot)["max_radius_fraction"], 0.5)
        pos[1, 1, 0] += 0.001
        with self.assertRaisesRegex(RuntimeError, "central"):
            vl.balance(pos, rot)

    def test_one_substep_with_one_hand_or_missing_thumb(self):
        for side in vl.SIDES:
            for part in (side, side + "_thumb"):
                rows = [
                    r for r in self.tr["contacts"] if not (r[0] == 880 and r[1].startswith(part))
                ]
                with self.assertRaisesRegex(RuntimeError, "bilateral"):
                    vl.verify(**dict(self.tr, contacts=rows))

    def test_forbidden_contacts(self):
        for a, b, err in (
            ("left_index_DIP_Link", "golf", "golf ball"),
            ("golf", "right_thumb_DIP_Link", "golf ball"),
            ("platter", "coaster", "Coaster"),
            ("desk", "Link4_L", "hit the table"),
            ("Link4_L", "Link4_R", "self-collision"),
            ("platter", "golf", "penetration"),
        ):
            with self.subTest(pair=(a, b)), self.assertRaisesRegex(RuntimeError, err):
                row = (920, a, b, "rigid", 0.1, 0.51, *vl.DESK, 0, 0, 1)
                vl.verify(**dict(self.tr, contacts=[*self.tr["contacts"], row]))

    def test_rest_needs_both_support_and_quiet(self):
        for i in range(3):
            poses = self.tr["poses"].copy()
            poses[-vl.REST - 1, i, 0] += 0.0006
            with self.assertRaisesRegex(RuntimeError, "settled"):
                vl.verify(**dict(self.tr, poses=poses))
        row = next(r for r in self.tr["contacts"] if r[0] == 1000 and r[1] == "left_thumb_DIP_Link")
        last_touch = (self.tr["steps"] - vl.REST, *row[1:])
        # Use the actual location of that tip at the start of the rest window.
        point = self.tr["links"][-vl.REST - 1, self.tr["names"].index(row[1]), :3] - [0, 0, 0.02]
        last_touch = (*last_touch[:6], *point, *last_touch[9:])
        with self.assertRaisesRegex(RuntimeError, "two seconds"):
            vl.verify(**dict(self.tr, contacts=[*self.tr["contacts"], last_touch]))
        rows = [r for r in self.tr["contacts"] if not (r[0] == 1600 and r[1] == "golf")]
        with self.assertRaisesRegex(RuntimeError, "two seconds"):
            vl.verify(**dict(self.tr, contacts=rows))

    def test_posture_both_hands_and_elbows(self):
        for side in vl.SIDES:
            links = self.tr["links"].copy()
            links[400, self.tr["names"].index(side + "_hand_base_link"), 3:] = Rotation.from_euler(
                "y", -15, degrees=True
            ).as_quat()
            with self.assertRaisesRegex(RuntimeError, "Palm turned up"):
                vl.verify(**dict(self.tr, links=links))
        links = self.tr["links"].copy()
        links[400, self.tr["names"].index("Link4_R"), 2] = 1.271
        with self.assertRaisesRegex(RuntimeError, "Elbow"):
            vl.verify(**dict(self.tr, links=links))

    def test_delayed_withdrawal(self):
        links = self.tr["links"].copy()
        links[-vl.REST - 1, self.tr["names"].index("left_hand_base_link"), :3] = self.tr["poses"][
            -1, 0, :3
        ] + [0, 0, 0.17]
        with self.assertRaisesRegex(RuntimeError, "did not withdraw"):
            vl.verify(**dict(self.tr, links=links))

    def test_incomplete_trace(self):
        for bad in (
            {"names": self.tr["names"][:-1]},
            {"steps": 2456},
            {"masses": [0.2, 0.046, 0.03]},
        ):
            with self.assertRaises(RuntimeError):
                vl.verify(**dict(self.tr, **bad))


class MT(unittest.TestCase):
    def setUp(self):
        self.regions = {side: [f + "_tip" for f in vl.DIGITS] + ["palm"] * 446 for side in vl.SIDES}
        self.air = {"platter": {"lift_step": 9, "land_step": 33}}
        self.rows = []
        for tick in range(1, 126):
            row = {"tick": tick, "step": tick * 8, "matrix_error": 0}
            for side in vl.SIDES:
                x = 0.9 if tick in (2, 3, 4) else 0
                row[side] = {
                    "targets": ["/World/Objects/platter"],
                    "depth_mm": [x] * 3 + [0, 0],
                    "pressure": [x] * 3 + [0] * 448,
                }
            self.rows.append(row)

    def test_aligned_readings(self):
        report = vl.verify_mt(self.rows, self.regions, self.air, len(self.rows))
        self.assertEqual(report["left"]["grip_ticks"], [2, 4])
        self.assertEqual(report["right"]["min_fingers"], 3)

    def test_missing_finger_or_pressure(self):
        for side in vl.SIDES:
            for field in ("depth_mm", "pressure"):
                rows = copy.deepcopy(self.rows)
                rows[2][side][field][2] = 0
                with self.assertRaisesRegex(RuntimeError, "three-finger"):
                    vl.verify_mt(rows, self.regions, self.air, len(self.rows))

    def test_touch_after_withdrawal(self):
        self.rows[-1]["left"]["pressure"][0] = 0.01
        with self.assertRaisesRegex(RuntimeError, "after withdrawal"):
            vl.verify_mt(self.rows, self.regions, self.air, len(self.rows))

    def test_wrong_target_or_alignment(self):
        for key, value in (("step", 23), ("tick", 4), ("matrix_error", 0.0001)):
            rows = copy.deepcopy(self.rows)
            rows[2][key] = value
            with self.assertRaisesRegex(RuntimeError, "sync"):
                vl.verify_mt(rows, self.regions, self.air, len(self.rows))
        self.rows[2]["right"]["targets"] = ["/World/Objects/golf"]
        with self.assertRaisesRegex(RuntimeError, "target"):
            vl.verify_mt(self.rows, self.regions, self.air, len(self.rows))
