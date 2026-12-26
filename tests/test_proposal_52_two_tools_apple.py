"""Offline regression tests for the two-tool apple transfer and tactile evidence."""

import hashlib
import unittest
from types import SimpleNamespace

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, TransferApple
from revobench.tabletop.apple import PHASES, plan
from revobench.tabletop.verify_apple import (
    BODIES,
    DIGITS,
    FRICTION,
    MASSES,
    MODELS,
    ORIGIN,
    RATE,
    REST,
    SIDES,
    START,
    SUBSTEPS,
    TASK,
    TOOLS,
    YAW,
    reporting_names,
    verify,
    verify_mt,
    vertices,
)


def contact(a, b, point=(0, 0, 0), normal=(0, 0, 1), *, pad=False):
    return [
        a,
        b,
        "soft" if pad else "rigid",
        0.7,
        1.1 if pad else 0.01,
        *point,
        *normal,
    ]


def fixture():
    """A shorter analytic success trace, independent of the shipped joint plan."""
    n = 1680 + REST
    t = np.arange(n)
    poses = np.zeros((n, 4, 7))
    poses[:, :, :3] = START
    poses[:, :, 3:] = Rotation.from_euler("z", YAW, degrees=True).as_quat()
    poses[:, 1, 1] = np.interp(t, [960, 1200], [-140, 60])
    poses[:, 1, 2] = np.interp(t, [720, 960, 1200, 1440], [36.15, 95, 95, 39.25])
    for j, sign in enumerate([-1, 1], 2):
        poses[:, j, 0] = sign * np.interp(
            t, [480, 720, 1440, 1680], [195, 144, 144, 195]
        )
        poses[:, j, 1] = np.interp(
            t, [480, 720, 960, 1200, 1440, 1680], [-145, -140, -140, 60, 60, -145]
        )
        poses[:, j, 2] = np.interp(
            t,
            [480, 600, 720, 960, 1200, 1440, 1560, 1680],
            [10.1, 32, 11, 70, 70, 14, 40, 10.1],
        )
    down = Rotation.from_matrix([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).as_quat()
    rows = []
    for k, p in enumerate(poses):
        touches = [contact("plate", "desk")]
        if k < 720:
            touches.append(contact("desk", "apple", normal=(0, 0, -1)))
        elif k >= 1440:
            touches.append(contact("apple", "plate"))
        else:
            touches.append(
                contact("apple", "spoon", p[1, :3] + [-20, 0, -30], (0.6, 0, 0.8))
            )
            touches.append(
                contact("spatula", "apple", p[1, :3] + [20, 0, -30], (0.6, 0, -0.8))
            )
        for i, (side, tool) in enumerate(zip(SIDES, TOOLS, strict=True)):
            if k < 480 or k >= 1680:
                touches.append(contact(tool, "desk"))
            else:
                for digit in DIGITS[:3]:
                    touches.append(
                        contact(
                            f"{side}_{digit}_DIP_Link", tool, p[i + 2, :3], pad=True
                        )
                    )
        palm_height = np.interp(k, [0, 480, 1680, n - 1], [1.1, 0.95, 1.1, 1.1])
        rows.append(
            {
                "step": k + 1,
                "poses": p,
                "elbow_m": 1.1,
                "hand_xyzw": [down, down],
                "palms_m": [[-0.2, 0.4, palm_height], [0.2, 0.4, palm_height]],
                "contacts": touches,
            }
        )
    ticks = n // SUBSTEPS
    props = {
        "plate": ["dish"],
        "apple": ["skin"],
        "spoon": ["steel", "grip"],
        "spatula": ["steel", "grip"],
    }
    return {
        "task": TASK,
        "samples": rows,
        "body_order": BODIES,
        "rate_hz": RATE,
        "steps": n,
        "ticks": ticks,
        "plan_ticks": ticks,
        "frames": [{} for _ in range(ticks)],
        "robot_links": sorted(reporting_names()),
        "masses_kg": dict(zip(BODIES, MASSES, strict=True)),
        "material_properties": {
            k: [[*FRICTION[m], 0] for m in names] for k, names in props.items()
        },
    }


class TestTransfer(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        self.rows = self.data["samples"]

    def rejects(self, message):
        with self.assertRaisesRegex(RuntimeError, message):
            verify(self.data)

    def test_transfer(self):
        result = verify(self.data)
        self.assertEqual(result["transfer_mm"], 200)
        self.assertAlmostEqual(result["peak_clearance_mm"], 59.055, places=2)
        self.assertEqual(result["min_loaded_pads"], [3, 3])
        self.assertEqual(result["safety"]["robot_links_reporting"], 66)
        self.assertEqual(result["robot_apple_contacts"], 0)
        self.assertEqual(result["rest_seconds"], 2)
        self.assertGreater(min(result["min_inward_load_N"]), 0)

    def test_direct_touch_outside_carry(self):
        self.rows[12]["contacts"].append(
            contact("apple", "left_index_DIP_Link", pad=True)
        )
        self.rejects("Robot touched apple")

    def test_one_substep_without_spoon(self):
        self.rows[1011]["contacts"].pop(1)
        self.rejects("Lost simultaneous")

    def test_overlap_is_not_load(self):
        self.rows[1213]["contacts"][2][3] = 0
        self.rejects("Lost simultaneous")

    def test_spoon_must_guard_side(self):
        self.rows[1100]["contacts"][1][-3:] = [0, 0, 1]
        self.rejects("Lost simultaneous")

    def test_short_lift(self):
        for row in self.rows:
            p = row["poses"]
            p[1, 2] = min(p[1, 2], 65.9)
        self.rejects("30 mm lift")

    def test_short_transfer(self):
        for row in self.rows:
            p = row["poses"]
            p[1, 1] = min(p[1, 1], 9.9)
        self.rejects("150 mm")

    def test_outside_dish(self):
        for k, row in enumerate(self.rows):
            row["poses"][1, 0] = np.interp(k, [1200, 1440], [0, 55])
        self.rejects("outside the plate")

    def test_one_step_short_of_rest(self):
        self.rows[-REST]["contacts"].pop(1)
        self.rejects("independent apple rest")

    def test_rolling_in_dish(self):
        self.rows[-200]["poses"][1, 3:] = Rotation.from_euler(
            "z", 3, degrees=True
        ).as_quat()
        self.rejects("still moving")

    def test_tool_still_touching_apple(self):
        row = self.rows[-REST]
        row["contacts"].append(contact("spoon", "apple", row["poses"][1, :3]))
        self.rejects("independent apple rest")

    def test_spoon_still_held(self):
        row = self.rows[-1]
        row["contacts"].append(
            contact("spoon", "left_index_DIP_Link", row["poses"][2, :3], pad=True)
        )
        self.rejects("parked and released")

    def test_tool_not_on_table(self):
        self.rows[-REST]["contacts"].pop()
        self.rejects("parked and released")

    def test_arm_not_withdrawn(self):
        self.rows[-1]["palms_m"][0][2] = 0.96
        self.rejects("Arms not withdrawn")

    def test_grip_loses_a_finger(self):
        self.rows[1220]["contacts"].pop()
        self.rejects("three-finger grip")

    def test_underhand(self):
        self.rows[900]["hand_xyzw"][0] = Rotation.from_euler(
            "y", -90, degrees=True
        ).as_quat()
        self.rejects("Palm turned up")

    def test_backwards_wrist(self):
        self.rows[930]["hand_xyzw"][1] = Rotation.from_matrix(
            [[0, 1, 0], [0, 0, -1], [-1, 0, 0]]
        ).as_quat()
        self.rejects("Thumb web")

    def test_penetration(self):
        self.rows[800]["contacts"][1][4] = 0.501
        self.rejects("Rigid penetration")

    def test_shoulder_height(self):
        self.rows[12]["elbow_m"] = 1.271
        self.rejects("Elbow height")

    def test_partial_reporting(self):
        self.data["robot_links"].pop()
        self.rejects("Missing robot links")

    def test_missing_substep(self):
        self.rows[201]["step"] += 1
        self.rejects("Incomplete 480 Hz")


class TestTactile(unittest.TestCase):
    def setUp(self):
        self.regions = {s: [d + "_tip" for d in DIGITS] + ["palm"] * 446 for s in SIDES}
        self.rows = []
        for i in range(1, 7):
            row = {
                "tick": i,
                "sensor_ticks": [i, i],
                "step": 8 * i,
                "matrix_error": 0.0,
            }
            for side, name in zip(SIDES, TOOLS, strict=True):
                row[side] = {
                    "targets": ["/World/Objects/" + name],
                    "depth_mm": [0.8, 1.5, 0.3, 0, 0],
                    "marker_mm": [0.1, 0.2, 0.1, 0, 0],
                    "pressure": [5, 3, 2] + [0] * 448,
                }
            self.rows.append(row)

    def check(self):
        return verify_mt(self.rows, self.regions, {"work_steps": [10, 39]}, 6)

    def test_synchronous(self):
        result = self.check()
        self.assertEqual(result["lag_frames"], 0)
        self.assertEqual(result["work_ticks"], [2, 5])
        for side in SIDES:
            self.assertEqual(result[side]["min_fingers"], 3)

    def test_missing_depth(self):
        self.rows[1]["left"]["depth_mm"][2] = 0
        with self.assertRaisesRegex(RuntimeError, "three active MT"):
            self.check()

    def test_pressure_on_different_finger(self):
        self.rows[4]["right"]["pressure"][2:4] = [0, 2]
        with self.assertRaisesRegex(RuntimeError, "three active MT"):
            self.check()

    def test_stale_right_sensor(self):
        self.rows[2]["sensor_ticks"][1] -= 1
        with self.assertRaisesRegex(RuntimeError, "out of sync"):
            self.check()

    def test_stale_pose(self):
        self.rows[3]["matrix_error"] = 0.0001
        with self.assertRaisesRegex(RuntimeError, "out of sync"):
            self.check()

    def test_wrong_target(self):
        self.rows[0]["right"]["targets"] = ["/World/Objects/apple"]
        with self.assertRaisesRegex(RuntimeError, "Wrong MT target"):
            self.check()


class TestAssets(unittest.TestCase):
    def test_scene_and_drives(self):
        self.assertIs(TASKS[TASK], TransferApple)
        self.assertEqual(PAIRS[TransferApple.target], TOOLS)
        stage = Usd.Stage.Open(str(MODELS.parent / "scenes" / (TASK + ".usda")))
        for name in ("Overview", "Detail", "Profile", "Cradle"):
            self.assertTrue(stage.GetPrimAtPath("/World/" + name).IsA(UsdGeom.Camera))
        motion = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
        self.assertEqual([str(p.GetPath()) for p in motion.Traverse()], ["/Motion"])
        attrs = motion.GetDefaultPrim().GetAuthoredAttributes()
        self.assertEqual([a.GetName() for a in attrs], ["jointTargetsRad"])
        q = np.asarray(attrs[0].Get()).reshape(-1, 2, 28)
        robot = SimpleNamespace(
            home=q[0], bounds=np.tile([-2 * np.pi, 2 * np.pi], (2, 28, 1))
        )
        self.assertEqual(len(plan(robot)), PHASES[-1][0])
        np.testing.assert_allclose(q[0], q[-1], atol=1e-6)

    def test_visible_colliders(self):
        visual = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
        physics = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
        bodies = [p for p in physics.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        table = bodies.pop(0)
        self.assertEqual(str(table.GetPath()), "/Table")
        self.assertTrue(table.GetAttribute("physics:kinematicEnabled").Get())
        self.assertEqual([p.GetName() for p in bodies], list(BODIES))
        for body, mass, start in zip(bodies, MASSES, START, strict=True):
            name = body.GetName()
            display = visual.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertFalse(body.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertEqual(
                body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0
            )
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), mass)
            for obj in (body, display):
                np.testing.assert_allclose(
                    obj.GetAttribute("xformOp:translate").Get(),
                    ORIGIN + np.array(start) * 0.001,
                )
            self.assertEqual(body.GetChildrenNames(), display.GetChildrenNames())
            count = 0
            for mesh in body.GetChildren():
                visible = display.GetChild(mesh.GetName())
                self.assertTrue(visible.IsA(UsdGeom.Mesh))
                self.assertTrue(mesh.GetAttribute("physics:collisionEnabled").Get())
                self.assertEqual(
                    mesh.GetAttribute("physics:approximation").Get(), "convexHull"
                )
                self.assertAlmostEqual(
                    mesh.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(
                    mesh.GetAttribute("physxCollision:restOffset").Get(), 0
                )
                for attr in ("points", "faceVertexCounts", "faceVertexIndices"):
                    self.assertEqual(
                        visible.GetAttribute(attr).Get(), mesh.GetAttribute(attr).Get()
                    )
                if name not in TOOLS:
                    self.assertEqual(
                        len(visible.GetAttribute("primvars:st").Get()),
                        len(visible.GetAttribute("points").Get()),
                    )
                    count += len(visible.GetAttribute("faceVertexCounts").Get())
                binding = mesh.GetRelationship("material:binding:physics").GetTargets()
                self.assertEqual(
                    [p.name for p in binding], [mesh.GetName().split("_")[0]]
                )
            if name not in TOOLS:
                self.assertEqual(count, 16384)
            else:
                grip = np.vstack(
                    [
                        c.GetAttribute("points").Get()
                        for c in body.GetChildren()
                        if c.GetName().startswith("grip_")
                    ]
                )
                np.testing.assert_allclose(
                    np.ptp(grip[:, 1:], axis=0) * 1000, [20, 20], atol=0.3
                )
        for k, expected in FRICTION.items():
            material = physics.GetPrimAtPath("/" + k)
            observed = [
                material.GetAttribute("physics:" + s + "Friction").Get()
                for s in ("static", "dynamic")
            ]
            np.testing.assert_allclose(observed, expected)
        np.testing.assert_allclose(
            np.ptp(vertices("apple"), 0), [75.448, 74.871, 71.889], atol=0.002
        )
        self.assertGreaterEqual(
            len(physics.GetPrimAtPath("/Objects/plate").GetChildren()), 65
        )

    def test_scan_textures(self):
        hashes = {
            "apple": "6fa13963ac7fec6d4819b6ebf0e4c5d54c6f339d5d7174ae5230f36abec30d56",
            "plate": "b0c5c1f8183a1c424c7ad28da4fadd7e5dc17ac93aa28a00acc575b70d7f6432",
        }
        stage = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
        for name, digest in hashes.items():
            tex = (
                stage.GetPrimAtPath("/World/Looks/" + name + "/Color")
                .GetAttribute("inputs:file")
                .Get()
            )
            with open(tex.resolvedPath, "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), digest)
