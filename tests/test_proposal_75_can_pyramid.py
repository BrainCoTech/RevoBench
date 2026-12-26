"""Can pyramid acceptance from independent poses, contact reports and MT data."""

import hashlib
import unittest

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, CanPyramid
from revobench.tabletop.verify_can_pyramid import (
    BODIES,
    DIGITS,
    FRICTION,
    HZ,
    MASS,
    MODELS,
    RADIUS,
    REST,
    SIDES,
    START,
    SUBSTEPS,
    TABLE,
    TASK,
    check_saddle,
    reporting_names,
    verify,
    verify_mt,
)


def report(step, a, b, force=1.0, depth=0.0, kind="rigid", nz=1.0):
    return (step, a, b, kind, force, depth, 0, 0.48, 0.85, np.sqrt(1 - nz * nz), 0, nz)


def example():
    """Synthetic observations. No controller labels or reference joint targets."""
    n = 4096
    t = np.arange(n)
    poses = np.zeros((n, 3, 7))
    poses[:, :, 6] = 1
    names = sorted(reporting_names())
    links = np.zeros((n, len(names), 7))
    links[:, :, 6] = 1
    overhand = Rotation.from_matrix([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).as_quat()
    for side, sign in zip(SIDES, (-1, 1), strict=True):
        links[:, names.index("Link4_" + side[0].upper()), 2] = 1.04
        palm = links[:, names.index(side + "_hand_base_link")]
        palm[:, :3] = [sign * 0.41, 0.36, 1.1]
        palm[:, 3:] = overhand
    contacts = []
    for i, (start, stop, dest) in enumerate([(260, 890, -40), (950, 1570, 40), (1900, 2520, 0)]):
        side = "left" if i == 0 else "right"
        name = BODIES[i]
        u = ((t - start) / (stop - start)).clip(0, 1)
        h = (1 - np.cos(np.pi * u)) / 2
        xyz = poses[:, i, :3]
        xyz[:, :2] = START[i] + h[:, None] * ([dest, 480] - START[i])
        xyz[:, 2] = TABLE + 33.6 + 62 * np.sin(np.pi * u) ** 2
        if i == 2:
            xyz[:, 2] += 54 * h
        xyz *= 0.001
        hand = links[:, names.index(side + "_hand_base_link")]
        hold = slice(start - 30, stop + 30)
        hand[hold, :3] = xyz[hold] + [0, -0.074, 0.131]
        for digit in ("thumb", "middle", "ring"):
            finger = f"{side}_{digit}_DIP_Link"
            links[hold, names.index(finger), :3] = xyz[hold] + [
                0,
                -0.06 if digit == "thumb" else 0.06,
                0.02,
            ]
            contacts.extend(
                report(k + 1, finger, name, 0.7, 1.0, "soft", 0.0)
                for k in range(hold.start, hold.stop)
            )
        for k in range(n):
            if k < start or (i < 2 and k >= stop):
                contacts.append(report(k + 1, name, "desk"))
            elif i == 2 and k >= stop:
                contacts.extend(
                    [
                        report(k + 1, name, BODIES[0], 0.6, nz=0.8),
                        report(k + 1, BODIES[1], name, 0.6, nz=-0.8),
                    ]
                )
    return {
        "poses": poses,
        "links": links,
        "names": names,
        "contacts": contacts,
        "masses": [MASS] * 3,
        "materials": [[FRICTION]] * 3,
        "steps": n,
        "plan_ticks": n // SUBSTEPS,
    }


class TestPyramid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.good = example()

    def setUp(self):
        self.data = {k: v.copy() if hasattr(v, "copy") else v for k, v in self.good.items()}

    def reject(self, message):
        with self.assertRaisesRegex(RuntimeError, message):
            verify(**self.data)

    def test_contact_defined_windows(self):
        result = verify(**self.data)
        self.assertEqual(result["air_steps"]["top_can"], [1901, 2520])
        self.assertEqual(result["rest_steps"], [4096 - 1440, 4096])
        self.assertEqual(result["rest_s"], 3)
        self.assertEqual(result["support_min_n"], [0.6, 0.6])
        self.assertEqual(result["upper_desk_contacts"], 0)
        self.assertEqual(result["safety"]["robot_links_reporting"], 66)
        self.assertEqual(result["vertex_drift_mm"], [0, 0, 0])
        for side in SIDES:
            self.assertGreater(result["posture"][side]["min_web_cos"], 0.99)

    def test_boundary_missing_one_sample_even_with_overlap(self):
        step = 4096 - 3 * HZ
        self.data["contacts"] = [
            c for c in self.data["contacts"] if not (c[0] == step and c[1] == BODIES[1])
        ]
        self.data["contacts"].extend(
            [
                report(step, BODIES[1], "desk"),
                report(step, BODIES[1], BODIES[2], 0, 0.04, nz=-0.8),
            ]
        )
        self.reject("two-sided")

    def test_no_force_in_wrong_direction(self):
        self.data["contacts"].append(report(3901, BODIES[0], BODIES[2], 0.9, nz=0.8))
        self.reject("does not support")

    def test_no_top_desk_overlap(self):
        self.data["contacts"].append(report(3003, "desk", BODIES[2], 0, 0.001))
        self.reject("touched desk")

    def test_free_rest_includes_withdrawal(self):
        self.data["contacts"].append(
            report(2656, "right_middle_DIP_Link", BODIES[2], 0, 0.01, "soft")
        )
        self.reject("Hand contact")
        self.data["contacts"].pop()
        self.data["links"][2655, self.data["names"].index("right_index_DIP_Link"), :3] = [
            0,
            0.48,
            1.02,
        ]
        self.reject("not withdrawn")

    def test_full_mesh_drift_detects_pure_roll(self):
        self.data["poses"][-1200:-1000, 2, 3:] = Rotation.from_euler(
            "y", np.sin(np.linspace(0, np.pi, 200)) * 2, degrees=True
        ).as_quat()
        self.reject("vertices moved")

    def test_axis_limits_and_saddle(self):
        pos = np.array([[[-40, 480, 33.6], [40, 480, 33.6], [0, 480, 87.6]]])
        axes = np.array([[[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]])

        def check():
            return check_saddle(pos, axes, np.ones((1, 2)), np.ones((1, 3)), np.zeros((1, 3), bool))

        self.assertEqual(check()["angle_max_deg"], [0, 0])
        axes[0, 2] = Rotation.from_euler("z", 10, degrees=True).apply([0, 1, 0])
        with self.assertRaisesRegex(RuntimeError, "axis mismatch"):
            check()
        axes[:] = Rotation.from_euler("x", 11, degrees=True).apply([0, 1, 0])
        with self.assertRaisesRegex(RuntimeError, "horizontal"):
            check()
        axes[:] = [0, 1, 0]
        pos[0, 2, 1] += 40
        with self.assertRaisesRegex(RuntimeError, "outside saddle"):
            check()

    def test_each_carry_requires_three_pads(self):
        for step in (460, 1250, 2382):
            with self.subTest(step=step):
                self.data["contacts"] = [
                    c for c in self.good["contacts"] if not (c[0] == step and "_ring_" in c[1])
                ]
                self.reject("opposing grasp")

    def test_first_bases_then_top(self):
        self.data["contacts"].append(
            report(975, "right_thumb_DIP_Link", BODIES[2], 0.1, 0.2, "soft")
        )
        self.reject("both bases")

    def test_natural_posture_on_each_hand(self):
        for side, tick in (("left", 450), ("right", 2020)):
            slot = self.data["names"].index(side + "_hand_base_link")
            for rotation, error in (
                (Rotation.from_euler("y", -90, degrees=True), "turned up"),
                (Rotation.from_euler("y", 90, degrees=True), "Thumb web"),
            ):
                with self.subTest(side=side, error=error):
                    self.data["links"][tick, slot, 3:] = rotation.as_quat()
                    self.reject(error)
                    self.data["links"][tick, slot, 3:] = self.good["links"][tick, slot, 3:]

    def test_shared_safety_and_missing_links(self):
        for a, b, mm, error in [
            ("Link4_L", "right_hand_base_link", 0, "self-collision"),
            ("Link6_R", "desk", 0, "hit the table"),
            (BODIES[0], "desk", 0.501, "Rigid penetration"),
        ]:
            self.data["contacts"].append(report(100, a, b, 0.3, mm))
            self.reject(error)
            self.data["contacts"].pop()
        self.data["links"][0, self.data["names"].index("Link4_R"), 2] = 1.271
        self.reject("Elbow height")
        self.data["names"].pop()
        self.reject("Incomplete")


class TestTactile(unittest.TestCase):
    def setUp(self):
        self.regions = {s: [d + "_tip" for d in DIGITS] + ["palm"] * 446 for s in SIDES}
        self.rows = []
        self.result = {
            "air_steps": dict(zip(BODIES, [(15, 31), (38, 55), (72, 88)], strict=True)),
            "rest_steps": [96, 112],
        }
        for i in range(1, 15):
            row = {"tick": i, "step": i * SUBSTEPS, "sensor_ticks": [i, i], "matrix_error": 0.0}
            for side, keys in (("left", BODIES[:1]), ("right", BODIES[1:])):
                active = any(
                    self.result["air_steps"][k][0] <= i * SUBSTEPS <= self.result["air_steps"][k][1]
                    for k in keys
                )
                readings = [0.3, 0.0, 0.2, 0.5, 0.0] if active else [0.0] * 5
                row[side] = {
                    "targets": ["/World/Objects/" + k for k in keys],
                    "depth_mm": readings.copy(),
                    "pressure": readings + [0.0] * 446,
                    "marker_mm": readings.copy(),
                }
            self.rows.append(row)

    def check(self):
        return verify_mt(self.rows, self.regions, self.result, len(self.rows))

    def test_three_windows(self):
        result = self.check()
        self.assertEqual(result["lag_ticks"], 0)
        self.assertEqual([result[k]["min_active"] for k in BODIES], [3, 3, 3])
        self.assertEqual(result["top_can"]["ticks"], [9, 11])

    def test_input_sync_and_binding(self):
        for key, wrong in (
            ("sensor_ticks", [5, 4]),
            ("step", 41),
            ("tick", 6),
            ("matrix_error", 1e-4),
        ):
            old = self.rows[4][key]
            self.rows[4][key] = wrong
            with self.assertRaisesRegex(RuntimeError, "sync"):
                self.check()
            self.rows[4][key] = old
        self.rows[5]["right"]["targets"].pop()
        with self.assertRaisesRegex(RuntimeError, "target"):
            self.check()

    def test_each_finger_must_have_both_readings(self):
        for i, side in ((2, "left"), (5, "right"), (9, "right")):
            for key, value in (("depth_mm", 0.15), ("pressure", 0.0)):
                values = self.rows[i][side][key]
                values[2] = value
                values[1] = 1.0
                with self.assertRaisesRegex(RuntimeError, "three-finger"):
                    self.check()
                values[1], values[2] = 0.0, 0.2
        self.rows[-2]["left"]["pressure"][24] = 0.1
        with self.assertRaisesRegex(RuntimeError, "after withdrawal"):
            self.check()


class TestAssets(unittest.TestCase):
    def test_scene_and_scan(self):
        self.assertIs(TASKS[TASK], CanPyramid)
        self.assertEqual(PAIRS[CanPyramid.target], (BODIES[0], BODIES[1:]))
        self.assertEqual(CanPyramid.robot, "tabletop_revotron")
        self.assertEqual(len(reporting_names()), 66)
        self.assertEqual(REST, 3 * HZ)
        stage = Usd.Stage.Open(str(MODELS.parent / "scenes" / f"{TASK}.usda"))
        for camera in ("Overview", "Profile", "Detail", "Grasp", "Lift", "Saddle", "Final"):
            self.assertTrue(stage.GetPrimAtPath("/World/" + camera).IsA(UsdGeom.Camera))
        path = MODELS.parent / "textures" / f"{TASK}.png"
        self.assertEqual(
            hashlib.sha256(path.read_bytes()).hexdigest(),
            "221306ee224fa52e7d768999179c2442354ed8afd0475b89b463261dc6fc7990",
        )
        with Image.open(path) as image:
            self.assertEqual(image.size, (4096, 4096))
            image.verify()
        atlas = stage.GetPrimAtPath("/World/Looks/Can/Atlas").GetAttribute("inputs:file").Get()
        self.assertTrue(path.samefile(atlas.resolvedPath))
        points = []
        for name in BODIES:
            body = stage.GetPrimAtPath("/World/Objects/" + name)
            self.assertEqual([p.GetName() for p in body.GetChildren()], ["scan"])
            scan = body.GetChild("scan")
            self.assertEqual(len(scan.GetAttribute("faceVertexCounts").Get()), 16384)
            self.assertEqual(len(scan.GetAttribute("primvars:st").Get()), 8746)
            v = np.asarray(scan.GetAttribute("points").Get())
            self.assertEqual(v.shape, (8746, 3))
            np.testing.assert_allclose(
                np.ptp(v, axis=0) * 1000, [67.911, 101.855, 67.743], atol=0.001
            )
            points.append(v)
        for v in points[1:]:
            np.testing.assert_array_equal(points[0], v)

    def test_dynamic_cans_on_original_flat_table(self):
        physics = Usd.Stage.Open(str(MODELS / f"{TASK}_physics.usdc"))
        scene = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in physics.Traverse()))
        self.assertEqual(
            {p.GetName() for p in physics.GetPseudoRoot().GetChildren()},
            {"Objects", "Table", "CanSurface"},
        )
        self.assertEqual(
            [p.GetName() for p in physics.GetPrimAtPath("/Objects").GetChildren()], list(BODIES)
        )
        (ref,) = physics.GetRootLayer().GetPrimAtPath("/Table").referenceList.explicitItems
        self.assertEqual(ref.assetPath, "./stack_blocks_physics.usdc")
        self.assertEqual(str(ref.primPath), "/Table")
        for material in ("/CanSurface", "/Table/Surface"):
            prim = physics.GetPrimAtPath(material)
            props = [
                prim.GetAttribute("physics:" + key).Get()
                for key in ("staticFriction", "dynamicFriction", "restitution")
            ]
            np.testing.assert_allclose(props, FRICTION)
        for name, (x, y) in zip(BODIES, START, strict=True):
            path = "/Objects/" + name
            obj = physics.GetPrimAtPath(path)
            self.assertTrue(obj.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(obj.GetAttribute("physics:kinematicEnabled").Get())
            self.assertFalse(obj.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertAlmostEqual(obj.GetAttribute("physics:mass").Get(), MASS)
            self.assertEqual(obj.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(obj.GetAttribute("physxContactReport:threshold").Get(), 0)
            xyz = obj.GetAttribute("xformOp:translate").Get()
            np.testing.assert_allclose(np.array(xyz) * 1000, [x, y, TABLE + RADIUS + 0.12])
            visual = scene.GetPrimAtPath("/World" + path)
            np.testing.assert_allclose(
                np.array(visual.GetAttribute("xformOp:transform").Get())[3, :3], xyz
            )
            parts = obj.GetChildren()
            self.assertEqual(
                {p.GetName() for p in parts},
                {"barrel"} | {f"{rim}_{j:02}" for rim in ("lid", "bottom") for j in range(14)},
            )
            for part in parts:
                self.assertTrue(part.GetAttribute("physics:collisionEnabled").Get())
                self.assertAlmostEqual(
                    part.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(part.GetAttribute("physxCollision:restOffset").Get(), 0)
                self.assertEqual(part.GetAttribute("physics:approximation").Get(), "convexHull")
                (binding,) = part.GetRelationship("material:binding:physics").GetTargets()
                self.assertEqual(str(binding), "/CanSurface")
                pts = np.asarray(part.GetAttribute("points").Get()) * 1000
                r = np.linalg.norm(pts[:, [0, 2]], axis=1)
                self.assertLessEqual(r.max(), RADIUS + 1e-4)
                if part.GetName() == "barrel":
                    np.testing.assert_allclose(r, RADIUS, atol=1e-4)
                    np.testing.assert_allclose([pts[:, 1].min(), pts[:, 1].max()], [-46.75, 44.75])
                else:
                    self.assertGreaterEqual(r.min(), 22.99)
                    self.assertLessEqual(np.abs(pts[:, 1]).max(), 51)


if __name__ == "__main__":
    unittest.main()
