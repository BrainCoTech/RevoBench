"""Analytic two-stroke reference, failures at individual steps, and native USD structure."""

import hashlib
import unittest

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, RollerSponge
from revobench.tabletop.verify_roller_sponge import (
    BARREL,
    BODIES,
    DIGITS,
    FOAM,
    GRIP,
    HALF_BARREL,
    HANDLE,
    HEIGHT,
    HZ,
    MASSES,
    MODELS,
    ORIGIN,
    PARK,
    RADIUS,
    SIDES,
    SPAN,
    SUBSTEPS,
    TASK,
    WIDTH,
    reporting_names,
    verify,
    verify_mt,
)


def fixture(*, distance=92, back=92, rotation=1, lift=True):
    n = 1600
    names = sorted(reporting_names())
    phases = ["Carry"] * 50 + ["Roll forward"] * 35 + ["Reverse"] * 5
    phases += ["Roll back"] * 35 + ["Recover"] * 75
    positions = np.arange(n)
    out = np.clip((positions - 400) / 279, 0, 1)
    returning = np.clip((positions - 720) / 279, 0, 1)
    y = np.interp(positions, [0, 200, 340, 1020, 1180], [PARK, PARK, -47, -47, PARK])
    y += distance * out - back * returning
    z = RADIUS + np.interp(
        positions,
        [0, 100, 200, 340, 400, 1020, 1090, 1200, 1280],
        [0, 0, 44, 44, HEIGHT, HEIGHT, 44, 44, 0],
    )
    if not lift:
        z[1020:] = RADIUS + HEIGHT * (1 - np.clip((positions[1020:] - 1020) / 260, 0, 1))
    poses = np.zeros((n, 2, 7))
    poses[:, 0, :3] = ORIGIN + np.column_stack((np.zeros(n), y, z)) / 1000
    poses[:, 0, 3:] = Rotation.from_euler(
        "x", -rotation * (distance * out - back * returning) / RADIUS
    ).as_quat()
    poses[:, 1, :3] = ORIGIN + [0, 0, HEIGHT / 2000]
    poses[:, 1, 6] = 1
    velocities = np.zeros((n, 2, 6))
    velocities[1:, :, :3] = np.diff(poses[:, :, :3], axis=0) * HZ
    velocities[1:, 0, 3] = (
        -np.diff(rotation * (distance * out - back * returning)) * HZ / RADIUS
    )
    links = np.zeros((n, len(names), 7))
    links[:, :, 6] = 1
    for i, side in enumerate(SIDES):
        links[:, names.index("Link4_" + side[0].upper()), 2] = 1.1
        palm = links[:, names.index(side + "_hand_base_link")]
        palm[:, :3] = poses[:, 0, :3] + [(-1) ** (i + 1) * 0.11, -0.085, 0.12]
        palm[:, 3:] = Rotation.from_matrix([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).as_quat()
        palm[:40, 2] = palm[1400:, 2] = 1.1
    contacts = []
    for i in range(n):
        contacts.append((i + 1, "sponge", "desk", "rigid", 1.0, 0.01, "", *ORIGIN))
        if i <= 100 or i >= 1280:
            contacts.append((i + 1, "pin", "desk", "rigid", 1.0, 0.01, "barrel", *ORIGIN))
        if 400 <= i <= 1020:
            point = ORIGIN + [0, y[i] / 1000, HEIGHT / 1000]
            contacts.append((i + 1, "sponge", "pin", "rigid", 1.2, 0.02, "barrel", *point))
        if 80 <= i < 1320:
            for side in SIDES:
                for digit in DIGITS[:3]:
                    contacts.append(
                        (
                            i + 1,
                            side + "_" + digit + "_DIP_Link",
                            "pin",
                            "soft",
                            0.4,
                            1.5,
                            side,
                            *ORIGIN,
                        )
                    )
    return {
        "poses": poses,
        "velocities": velocities,
        "links": links,
        "names": names,
        "contacts": contacts,
        "masses": MASSES,
        "materials": [[BARREL, GRIP, GRIP], [FOAM]],
        "phases": phases,
        "steps": n,
        "plan_ticks": n // SUBSTEPS,
    }


class TestRolling(unittest.TestCase):
    def test_both_strokes(self):
        metrics = verify(**fixture())
        for key in ("forward", "return"):
            self.assertAlmostEqual(metrics[key]["distance_mm"], 92)
            self.assertAlmostEqual(metrics[key]["coverage"], 92 / SPAN)
            self.assertAlmostEqual(metrics[key]["rolling_ratio"], 1)
        self.assertLess(metrics["forward"]["angle_rad"], 0)
        self.assertGreater(metrics["return"]["angle_rad"], 0)
        self.assertEqual(metrics["min_fingers"], [3, 3])
        self.assertEqual(metrics["safety"]["robot_links_reporting"], 66)

    def test_short_stroke(self):
        for args in ({"distance": 0.799 * SPAN}, {"back": 0.799 * SPAN}, {"back": 0}):
            with self.subTest(args=args), self.assertRaisesRegex(RuntimeError, "80%"):
                verify(**fixture(**args))

    def test_missing_return(self):
        f = fixture()
        f["phases"][90:125] = ["Recover"] * 35
        with self.assertRaisesRegex(RuntimeError, "return stroke"):
            verify(**f)

    def test_no_spin_wrong_direction_and_sliding(self):
        for ratio in (0, -1, 0.84, 1.16):
            with self.subTest(ratio=ratio), self.assertRaisesRegex(RuntimeError, "slip"):
                verify(**fixture(rotation=ratio))

    def test_spin_cannot_compensate_a_slide(self):
        f = fixture()
        angle = -np.clip((np.arange(280) - 140) / 139, 0, 1) * 92 / RADIUS
        f["poses"][400:680, 0, 3:] = Rotation.from_euler("x", angle).as_quat()
        with self.assertRaisesRegex(RuntimeError, "slip"):
            verify(**f)

    def test_sponge_shift(self):
        f = fixture()
        f["poses"][610, 1, 0] += 0.0201
        with self.assertRaisesRegex(RuntimeError, "20 mm"):
            verify(**f)

    def test_missing_compression_at_turnaround(self):
        f = fixture()
        f["contacts"] = [c for c in f["contacts"] if c[:3] != (700, "sponge", "pin")]
        with self.assertRaisesRegex(RuntimeError, "Interrupted barrel"):
            verify(**f)

    def test_end_cap_and_non_cylindrical_contact(self):
        for section, x, reason in (
            ("left", 0, "Wrong rolling"),
            ("barrel", 0.06, "cylindrical"),
        ):
            f = fixture()
            f["contacts"].append(
                (490, "pin", "sponge", "rigid", 0.5, 0.01, section, x, 0.45, 0.841)
            )
            with self.subTest(section=section), self.assertRaisesRegex(RuntimeError, reason):
                verify(**f)

    def test_penetration_self_contact_and_table(self):
        for a, b, depth, reason in [
            ("pin", "sponge", 0.501, "Rigid penetration"),
            ("Link4_R", "Link4_L", 0.01, "self-collision"),
            ("left_index_DIP_Link", "desk", 0, "hit the table"),
        ]:
            f = fixture()
            f["contacts"].append((508, a, b, "rigid", 1, depth, "barrel", *ORIGIN))
            with self.subTest(a=a, b=b), self.assertRaisesRegex(RuntimeError, reason):
                verify(**f)

    def test_unloaded_finger(self):
        f = fixture()
        f["contacts"] = [c for c in f["contacts"] if c[:2] != (804, "left_middle_DIP_Link")]
        with self.assertRaisesRegex(RuntimeError, "opposing"):
            verify(**f)

    def test_no_final_lift(self):
        with self.assertRaisesRegex(RuntimeError, "lift clear"):
            verify(**fixture(lift=False))

    def test_still_gripped_missing_support_or_moving(self):
        for case in ["grip", "desk", "speed", "spin"]:
            f = fixture()
            if case == "grip":
                f["contacts"].append(
                    (1600, "pin", "right_index_DIP_Link", "soft", 0.3, 0.5, "right", *ORIGIN)
                )
            elif case == "desk":
                f["contacts"] = [c for c in f["contacts"] if c[:2] != (1500, "pin")]
            else:
                f["velocities"][-1, 0, 0 if case == "speed" else 3] = 0.1
            with self.subTest(case=case), self.assertRaisesRegex(RuntimeError, "settled"):
                verify(**f)

    def test_elbow_and_underhand(self):
        f = fixture()
        f["links"][101, f["names"].index("Link4_L"), 2] = 1.271
        with self.assertRaisesRegex(RuntimeError, "Elbow"):
            verify(**f)
        for side in SIDES:
            f = fixture()
            f["links"][503, f["names"].index(side + "_hand_base_link"), 3:] = (
                Rotation.from_euler("y", -1).as_quat()
            )
            with (
                self.subTest(side=side),
                self.assertRaisesRegex(RuntimeError, "Palm turned up"),
            ):
                verify(**f)

    def test_arms_not_withdrawn(self):
        f = fixture()
        f["links"][-1, f["names"].index("left_hand_base_link"), 2] = 0.94
        with self.assertRaisesRegex(RuntimeError, "withdrawn"):
            verify(**f)


class TestTactile(unittest.TestCase):
    def setUp(self):
        self.regions = {s: [d + "_tip" for d in DIGITS] + ["palm"] * 446 for s in SIDES}
        self.samples = []
        for i in range(1, 11):
            row = {"tick": i, "step": 8 * i, "sensor_ticks": [i, i], "matrix_error": 0.0}
            for side in SIDES:
                signal = 1.0 if 2 <= i <= 9 else 0.0
                row[side] = {
                    "targets": ["/World/Objects/pin"],
                    "depth_mm": [signal] * 5,
                    "marker_mm": [0.0] * 5,
                    "pressure": [signal] * 3 + [0.0] * 448,
                }
            self.samples.append(row)

    def check(self):
        return verify_mt(self.samples, self.regions, {"work_steps": [9, 72]}, 10)

    def test_simultaneous_depth_and_pressure(self):
        result = self.check()
        self.assertEqual(result["work_ticks"], 8)
        for side in SIDES:
            self.assertEqual(result[side]["min_fingers"], 3)

    def test_missing_or_mismatched_finger(self):
        for side in SIDES:
            for key in ("depth_mm", "pressure"):
                values = self.samples[4][side][key]
                values[2] = 0.0
                with (
                    self.subTest(side=side, key=key),
                    self.assertRaisesRegex(RuntimeError, "three active"),
                ):
                    self.check()
                values[2] = 1.0

    def test_wrong_target(self):
        self.samples[4]["right"]["targets"] = ["/World/Objects/sponge"]
        with self.assertRaisesRegex(RuntimeError, "target"):
            self.check()

    def test_sync(self):
        for field, value in [
            ("tick", 4),
            ("step", 39),
            ("sensor_ticks", [5, 4]),
            ("matrix_error", 1e-4),
        ]:
            old = self.samples[4][field]
            self.samples[4][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "sync"):
                self.check()
            self.samples[4][field] = old


class TestAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.display = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
        cls.physics = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))

    def test_registration(self):
        self.assertIs(TASKS[TASK], RollerSponge)
        self.assertEqual(RollerSponge.robot, "tabletop_revotron")
        self.assertEqual(PAIRS[RollerSponge.target], ("pin", "pin"))
        scene = Usd.Stage.Open(str(MODELS.parent / "scenes" / (TASK + ".usda")))
        for name in ["Overview", "Detail", "Hands", "Profile", "Contact"]:
            self.assertTrue(scene.GetPrimAtPath("/World/" + name).IsA(UsdGeom.Camera))
        self.assertTrue(scene.GetPrimAtPath("/World/Robot/Model/left_hand_base_link"))
        self.assertTrue(scene.GetPrimAtPath("/World/Objects/pin/scan"))

    def test_scans_and_turning_profile(self):
        expected = [
            (19136, 35604, "df7a34763a74351eeac0345adbb6705d139c9412999dbf5c3bccafd28bb22677"),
            (8416, 16384, "6142ea452b074fa976ed29e0836af0e1ba2216720d483fe9efaa529c78a001f5"),
        ]
        for name, (vertices, faces, digest) in zip(BODIES, expected, strict=True):
            scan = self.display.GetPrimAtPath("/World/Objects/" + name + "/scan")
            points = np.array(scan.GetAttribute("points").Get()) * 1000
            self.assertEqual(len(points), vertices)
            self.assertEqual(len(scan.GetAttribute("primvars:st").Get()), vertices)
            self.assertEqual(len(scan.GetAttribute("faceVertexCounts").Get()), faces)
            atlas = self.display.GetPrimAtPath("/World/Looks/" + name + "/Atlas")
            file = atlas.GetAttribute("inputs:file").Get()
            self.assertEqual(file.path, f"../textures/{TASK}_{name}.png")
            self.assertEqual(
                hashlib.sha256((MODELS / file.path).read_bytes()).hexdigest(), digest
            )
            if name == "sponge":
                np.testing.assert_allclose(
                    np.ptp(points, axis=0), [WIDTH, SPAN, HEIGHT], atol=0.001
                )
            else:
                x = abs(points[:, 0])
                radial = np.linalg.norm(points[:, 1:], axis=1)
                np.testing.assert_allclose(radial[x < HALF_BARREL], RADIUS, atol=1e-4)
                np.testing.assert_allclose(radial[(x > 68) & (x < 143)], HANDLE, atol=1e-4)
                self.assertAlmostEqual(np.ptp(points[:, 0]), 320, delta=0.1)

    def test_only_two_free_bodies_and_no_joints(self):
        stage = self.physics
        roots = {p.GetName() for p in stage.GetPseudoRoot().GetChildren()}
        self.assertEqual(roots, {"Objects", "Table", "Foam", "Wax", "Wood"})
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse()))
        objects = stage.GetPrimAtPath("/Objects")
        self.assertEqual({p.GetName() for p in objects.GetChildren()}, set(BODIES))
        self.assertEqual(
            [p.GetName() for p in Usd.PrimRange(objects) if p.HasAPI(UsdPhysics.RigidBodyAPI)],
            list(BODIES),
        )
        for name, mass in zip(BODIES, MASSES, strict=True):
            body = objects.GetChild(name)
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertFalse(body.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), mass)
            for key in ("lockedPosAxis", "lockedRotAxis"):
                self.assertFalse(body.GetAttribute("physxRigidBody:" + key).Get())
            view = self.display.GetPrimAtPath("/World/Objects/" + name)
            np.testing.assert_allclose(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(view).GetLocalTransformation(),
            )
            parts = (
                {"barrel": BARREL, "left": GRIP, "right": GRIP}
                if name == "pin"
                else {"foam": FOAM}
            )
            self.assertEqual({p.GetName() for p in body.GetChildren()}, set(parts))
            for part, material in parts.items():
                shape = body.GetChild(part)
                self.assertTrue(shape.HasAPI(UsdPhysics.CollisionAPI))
                self.assertAlmostEqual(
                    shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(shape.GetAttribute("physxCollision:restOffset").Get(), 0)
                (path,) = shape.GetRelationship("material:binding:physics").GetTargets()
                mat = stage.GetPrimAtPath(path)
                props = [
                    mat.GetAttribute("physics:" + k).Get()
                    for k in ("staticFriction", "dynamicFriction", "restitution")
                ]
                np.testing.assert_allclose(props, material)
                if name == "pin":
                    self.assertTrue(shape.IsA(UsdGeom.Capsule))
                    self.assertEqual(shape.GetAttribute("axis").Get(), "X")
                    self.assertAlmostEqual(
                        shape.GetAttribute("radius").Get() * 1000,
                        RADIUS if part == "barrel" else HANDLE,
                    )
                else:
                    np.testing.assert_allclose(
                        np.array(shape.GetAttribute("xformOp:scale").Get()) * 1000,
                        [WIDTH, SPAN, HEIGHT],
                    )
