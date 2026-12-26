"""Analytic acceptance boundaries for brush extraction, independent of Kit."""

import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS
from revobench.tabletop.brushpen import ExtractBrushpen, plan
from revobench.tabletop.verify_brushpen import (
    BODIES,
    DIGITS,
    MODELS,
    ORIGIN,
    PHASES,
    RATE,
    SETTLE,
    SIDES,
    TASK,
    WORK,
    book_limits,
    check_path,
    check_surfaces,
    contact_history,
    expected_links,
    geometry,
    measure,
    verify,
    verify_mt,
)


def fixture():
    """A corner rests across a horizontal shaft. The shaft clears, rises and lands."""
    ticks = PHASES[-1][0]
    t = np.arange(1, 8 * ticks + 1) / 8
    move = np.clip((t - 284) / 72, 0, 1)
    lower = np.clip((t - 340) / 15, 0, 1)
    carry = np.clip((t - 365) / 44, 0, 1)
    lift = 10 * np.sin(np.pi * carry) ** 2
    poses = np.zeros((len(t), 2, 7))
    poses[:, 0, :3] = [-83.58, -40.61, 20.8]
    poses[:, 0, 2] -= 9.3 * lower
    poses[:, 0, 3:] = Rotation.from_euler(
        "zx", np.column_stack((np.full_like(t, -35), -4.17 * (1 - lower))), degrees=True
    ).as_quat()
    poses[:, 1, 0] = 45 + 118 * move
    poses[:, 1, 1] = -155 + 20 * carry
    poses[:, 1, 2] = 8.958 + lift
    poses[:, 1, 6] = 1
    palm = Rotation.from_euler("y", 90, degrees=True).as_quat()

    def pair(a, b, x=0, shape="barrel", kind="rigid"):
        load = {"book": 3.777, "brushpen": 0.422}.get(a, 1.0) if b == "desk" else 1.0
        return (a, b, kind, load, 0.0, x, -155, 9, 0, 0, 1, shape, shape)

    rows = []
    for i, tick in enumerate(t):
        contacts = [pair("book", "desk")]
        x = poses[i, 1, 0]
        if lift[i] < 1e-5:
            contacts.append(pair("brushpen", "desk", x))
        if tick < 306:
            contacts.append(pair("book", "brushpen", x - 90, "tail"))
        for j, (start, stop) in enumerate(((205, 455), (255, 430))):
            if start <= tick <= stop:
                for digit in DIGITS[:3]:
                    link = f"{SIDES[j]}_{digit}_DIP_Link"
                    contacts.append(
                        pair(link, BODIES[j], x if j else -110, kind="soft")
                    )
        rows.append(
            {
                "step": i + 1,
                "poses": poses[i],
                "contacts": contacts,
                "hand_xyzw": [palm, palm],
                "elbow_m": 1.1,
            }
        )
    return {
        "task": TASK,
        "rate_hz": RATE,
        "body_order": BODIES,
        "origin_m": ORIGIN,
        "robot_links": sorted(expected_links()),
        "samples": rows,
        "steps": len(t),
        "ticks": ticks,
        "plan_ticks": ticks,
        "frames": [{} for _ in range(ticks)],
        "masses_kg": {"book": 0.385, "brushpen": 0.043},
        "material_properties": {
            "book": [[0.25, 0.20, 0]],
            "brushpen": [[0.25, 0.20, 0], [0.95, 0.85, 0]],
        },
    }


class BrushpenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()
        rows = cls.data["samples"]
        cls.pos, cls.rot = measure([r["poses"] for r in rows])
        cls.loads, cls.vertical, cls.touches, _ = contact_history(
            rows, expected_links(), cls.pos, cls.rot
        )

    def test_extraction(self):
        result = verify(self.data)
        self.assertGreater(result["initial_covered_mm"], 15)
        self.assertGreater(result["initial_exposed_tail_mm"], 0)
        self.assertGreater(result["final_gap_mm"], 20)
        self.assertEqual(result["tip_contacts"], 0)
        self.assertEqual(result["safety"]["robot_links_reporting"], 66)

    def test_unsafe_hands_and_reports(self):
        rows = self.data["samples"].copy()
        index = 300 * 8
        original = rows[index]
        for j in (0, 1):
            palms = original["hand_xyzw"].copy()
            palms[j] = Rotation.from_euler("y", -90, degrees=True).as_quat()
            rows[index] = dict(original, hand_xyzw=palms)
            with self.assertRaisesRegex(RuntimeError, "Palm turned up"):
                verify(dict(self.data, samples=rows))
        for patch, message in [
            ({"elbow_m": 1.271}, "Elbow"),
            (
                {
                    "contacts": [
                        (
                            "left_index_DIP_Link",
                            "desk",
                            "soft",
                            0.1,
                            1.0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            "pad",
                            "desk",
                        )
                    ]
                },
                "hit the table",
            ),
            (
                {
                    "contacts": [
                        (
                            "book",
                            "desk",
                            "rigid",
                            1,
                            0.501,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            "cover",
                            "desk",
                        )
                    ]
                },
                "Rigid penetration",
            ),
        ]:
            rows[index] = dict(original, **patch)
            with self.assertRaisesRegex(RuntimeError, message):
                verify(dict(self.data, samples=rows))
        with self.assertRaisesRegex(RuntimeError, "reporting"):
            verify(dict(self.data, robot_links=self.data["robot_links"][:-1]))
        with self.assertRaisesRegex(RuntimeError, "Incomplete run"):
            verify(dict(self.data, samples=rows[:-1]))

    def test_no_hand_or_cover_on_bristles(self):
        for a, b, shape, x in [
            ("brushpen", "right_index_DIP_Link", "hairs", 90),
            ("book", "brushpen", "point", 110),
            ("brushpen", "book", "shaft", 89),
        ]:
            contact = (a, b, "rigid", 0.1, 0.0, 45 + x, -155, 9, 0, 0, 1, shape, shape)
            with (
                self.subTest(pair=(a, b), shape=shape),
                self.assertRaisesRegex(RuntimeError, "tip"),
            ):
                contact_history(
                    [{"contacts": [contact]}], expected_links(), self.pos, self.rot
                )

    def test_book_limiting_positions(self):
        book = np.array([[0.0, 0.0, 0.0], [12.0, 16.0, 30.0]])
        rotation = np.array([np.eye(3), np.eye(3)])
        book_limits(book, rotation)
        turn = Rotation.from_euler("z", [0, 10], degrees=True).as_matrix()
        with self.assertRaisesRegex(RuntimeError, "Book corner"):
            book_limits(np.zeros_like(book), turn)
        for delta, msg in [([0.1, 0, 0], "slipped"), ([0, 0, 0.1], "lifted")]:
            with self.assertRaisesRegex(RuntimeError, msg):
                book_limits(book + [np.zeros(3), delta], rotation)
        # Endpoints lie beyond both narrow edges. Only the middle intersects.
        rot = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        with self.assertRaisesRegex(RuntimeError, "intersects book"):
            check_surfaces([rot], [np.zeros(3)])

    def test_contact_sequence_and_support(self):
        for message, field, where, value in [
            ("initial shaft overlap", 0, (slice(0, SETTLE), 1, 0), 150),
            ("book load", 1, (slice(0, SETTLE), 2), 0),
            ("Incomplete extraction", 0, (slice(-SETTLE, None), 1, 0), 45),
            ("along the shaft", 0, (302 * 8, 1, 1), -134),
            ("Missing lift", 0, (slice(None), 1, 2), 8.958),
            ("Bristles", 0, (375 * 8, 1, 2), 5.5),
            ("final desk support", 1, (-1, 1), 0),
            ("Incomplete desk load", 1, (slice(-SETTLE, None), 1), 0.02),
            ("Brush floating", 0, (slice(-SETTLE, None), 1, 2), 11),
            ("released early", 2, (313 * 8, 0), False),
            ("thumb opposition", 3, (330 * 8, 1, 0), 0),
            ("multi-finger", 3, (330 * 8, 1, 2), 0),
            ("Unsettled", 0, (-50, 1, 0), 159),
        ]:
            arrays = [self.pos, self.vertical, self.touches, self.loads]
            arrays[field] = arrays[field].copy()
            arrays[field][where] = value
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                check_path(arrays[0], self.rot, *arrays[1:])

    def test_bad_motion_and_materials(self):
        poses = np.array([r["poses"] for r in self.data["samples"]])
        poses[3010, 1, 0] += 6
        with self.assertRaisesRegex(RuntimeError, "Discontinuous path"):
            measure(poses)
        materials = {
            **self.data["material_properties"],
            "brushpen": [[0.25, 0.2, 0], [0.95, 0.85, 0.05]],
        }
        with self.assertRaisesRegex(RuntimeError, "Unexpected material"):
            verify(dict(self.data, material_properties=materials))
        masses = {**self.data["masses_kg"], "brushpen": 0.004}
        with self.assertRaisesRegex(RuntimeError, "Wrong mass"):
            verify(dict(self.data, masses_kg=masses))

    def test_same_digit_depth_and_pressure(self):
        for rate in (30, 60):
            ticks = np.arange(60 // rate, 631, 60 // rate)
            depth = np.zeros((len(ticks), 2, 5))
            for j, (a, b) in enumerate(WORK.values()):
                depth[(ticks >= a) & (ticks <= b), j, :3] = 0.8
            pressure = depth.copy()
            result = verify_mt(ticks, depth, pressure, rate=rate)
            for j, side in enumerate(SIDES):
                self.assertEqual(result[side]["min_digits"], 3)
                broken = pressure.copy()
                broken[ticks == 310, j, 2:4] = [0, 0.6]
                with self.assertRaisesRegex(RuntimeError, side):
                    verify_mt(ticks, depth, broken, rate=rate)
            with self.assertRaisesRegex(RuntimeError, "Missing MT frame"):
                verify_mt(ticks[1:], depth[1:], pressure[1:], rate=rate)


class BrushpenAssets(unittest.TestCase):
    def test_registration_and_motion(self):
        self.assertIs(TASKS[TASK], ExtractBrushpen)
        self.assertEqual(PAIRS[ExtractBrushpen.target], BODIES)
        robot = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
        joints = robot.GetPrimAtPath("/revotron_bimanual/joints")
        names = []
        for side in SIDES:
            names.extend(f"Joint{i}_{side[0].upper()}" for i in range(1, 8))
            for digit in DIGITS:
                base = ("CMP", "CMR") if digit == "thumb" else ("MPR",)
                names.extend(
                    f"{side}_{digit}_{key}_joint"
                    for key in (*base, "MCP", "PIP", "DIP")
                )
        values = np.deg2rad(
            [
                [joints.GetChild(n).GetAttribute(key).Get() for n in names]
                for key in (
                    "drive:angular:physics:targetPosition",
                    "physics:lowerLimit",
                    "physics:upperLimit",
                )
            ]
        )
        home, lo, hi = values.reshape(3, 2, 28)
        motion = plan(SimpleNamespace(home=home, bounds=np.stack([lo, hi], axis=2)))
        self.assertEqual(len(motion), 630)
        self.assertEqual(np.stack([q for _, q in motion]).shape, (630, 56))
        self.assertEqual(
            list(dict.fromkeys(label for label, _ in motion)),
            [label for _, label in PHASES],
        )
        layer = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
        self.assertEqual(list(layer.Traverse()), [layer.GetDefaultPrim()])
        self.assertEqual(
            [a.GetName() for a in layer.GetDefaultPrim().GetAuthoredAttributes()],
            ["jointTargetsRad"],
        )

    def test_matched_dynamic_meshes(self):
        visual = Usd.Stage.Open(str(MODELS.parent / "scenes" / (TASK + ".usda")))
        physics = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
        self.assertEqual(
            [p.GetName() for p in physics.GetPrimAtPath("/Objects").GetChildren()],
            list(BODIES),
        )
        for key, mass in zip(BODIES, (0.385, 0.043), strict=True):
            obj = physics.GetPrimAtPath("/Objects/" + key)
            shown = visual.GetPrimAtPath("/World/Objects/" + key)
            self.assertEqual(obj.GetChildrenNames(), shown.GetChildrenNames())
            self.assertFalse(obj.GetAttribute("physics:kinematicEnabled").Get())
            self.assertTrue(obj.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertIs(
                obj.GetAttribute("physxRigidBody:disableGravity").Get(), False
            )
            self.assertEqual(obj.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(obj.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertAlmostEqual(obj.GetAttribute("physics:mass").Get(), mass)
            for attr in ("xformOp:translate", "xformOp:orient"):
                self.assertEqual(
                    obj.GetAttribute(attr).Get(), shown.GetAttribute(attr).Get()
                )
            for mesh in obj.GetChildren():
                name = mesh.GetName()
                self.assertTrue(
                    mesh.IsA(UsdGeom.Mesh) and mesh.HasAPI(UsdPhysics.CollisionAPI)
                )
                self.assertEqual(
                    mesh.GetAttribute("physics:approximation").Get(), "convexHull"
                )
                self.assertAlmostEqual(
                    mesh.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(
                    mesh.GetAttribute("physxCollision:restOffset").Get(), 0
                )
                for attr in ("points", "faceVertexIndices", "faceVertexCounts"):
                    self.assertEqual(
                        mesh.GetAttribute(attr).Get(),
                        shown.GetChild(name).GetAttribute(attr).Get(),
                    )
                (path,) = mesh.GetRelationship("material:binding:physics").GetTargets()
                mat = physics.GetPrimAtPath(path)
                actual = [
                    mat.GetAttribute("physics:" + k).Get()
                    for k in ("staticFriction", "dynamicFriction", "restitution")
                ]
                np.testing.assert_allclose(
                    actual, [0.95, 0.85, 0] if name == "barrel" else [0.25, 0.2, 0]
                )
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in physics.Traverse()))
        cover = visual.GetPrimAtPath("/World/Objects/book/hardcover")
        self.assertGreater(len(cover.GetAttribute("faceVertexCounts").Get()), 30000)
        for part in ("hardcover", "barrel", "hairs"):
            atlas = visual.GetPrimAtPath("/World/Looks/" + part + "/atlas")
            with Image.open(
                atlas.GetAttribute("inputs:file").Get().resolvedPath
            ) as image:
                self.assertGreaterEqual(min(image.size), 512)
                self.assertGreater(np.std(np.asarray(image)), 10)
        parts = geometry()[2]
        self.assertNotIn("grip", parts)
        self.assertTrue(
            {"hairs", "point", "barrel", "ferrule", "shaft"} <= parts.keys()
        )
        self.assertAlmostEqual(
            np.ptp(np.vstack(list(parts.values()))[:, 0]), 238, places=4
        )
        np.testing.assert_allclose(
            np.linalg.norm(parts["barrel"][:, 1:], axis=1), 9, atol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
