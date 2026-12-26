"""Analytic passage and adversarial checks for the native L-piece skill."""

import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, ExtractL
from revobench.tabletop.l_piece_motion import carry
from revobench.tabletop.verify_l_piece import (
    BASIS,
    BODIES,
    DIGITS,
    GOAL,
    HALF_SIZE,
    HZ,
    MASSES,
    MODELS,
    ORIGIN,
    START,
    SUBSTEPS,
    TARGET,
    TASK,
    check_contacts,
    geometry,
    opening,
    passage,
    reporting_names,
    verify,
    verify_mt,
)


def fixture():
    """Idealized 480 Hz observations for exercising the oracle without Kit."""
    path = np.vstack(([*START, 18, 0], carry()))
    time = np.arange(0, len(path) - 1, 0.25)
    travel = np.column_stack([np.interp(time, np.arange(len(path)), v) for v in path.T])
    frames = np.vstack(
        (
            np.linspace([*START, 0.22, 0], path[0], 48),
            travel,
            np.linspace(path[-1], [*GOAL, 0, 0], 48),
            [[*GOAL, 0, 0]] * (HZ // 2),
        )
    )
    n = len(frames)
    pos = np.tile(geometry()[0], (n, 1, 1))
    pos[:, 0] = frames[:, :3]
    rot = np.tile(np.eye(3), (n, 3, 1, 1))
    rot[:, 0] = Rotation.from_euler("z", frames[:, 3], degrees=True).as_matrix()
    names = sorted(reporting_names())
    links = np.zeros((n, len(names), 7))
    links[:, :, 6] = 1
    for side in "LR":
        links[:, names.index(f"Link4_{side}"), 2] = 1.04
    # Local X faces the desk, Y points toward the leading end.
    hand = BASIS @ rot[:, 0] @ np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    links[:, names.index("right_hand_base_link"), 3:] = Rotation.from_matrix(hand).as_quat()
    contacts = [
        (step, f"right_{finger}_DIP_Link", "l_piece", "soft", 0.2, 1.0)
        for step in range(1, n - HZ // 2 + 1)
        for finger in DIGITS
    ]
    contacts += [
        (step, "desk", name, "rigid", mass * 9.81, 0.01)
        for step in range(n - HZ // 2 + 1, n + 1)
        for name, mass in zip(BODIES, MASSES, strict=True)
    ]
    return pos, rot, names, links, contacts


class TestPassage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pos, cls.rot, cls.names, cls.links, cls.contacts = fixture()
        cls.ends, cls.gap = opening(cls.pos, cls.rot)
        cls.held, cls.metrics = passage(cls.pos, cls.rot, cls.ends)

    def test_complete_trace(self):
        n = len(self.pos)
        poses = np.empty((n, 3, 7))
        poses[:, :, :3] = ORIGIN + self.pos @ BASIS.T / 1000
        poses[:, :, 3:] = (
            Rotation.from_matrix((BASIS @ self.rot).reshape(-1, 3, 3)).as_quat().reshape(n, 3, 4)
        )
        smooth = [0.32, 0.28, 0]
        result = verify(
            poses=poses,
            links=self.links,
            names=self.names,
            contacts=self.contacts,
            masses=MASSES,
            materials=[[smooth, [0.95, 0.85, 0]], [smooth], [smooth]],
            steps=n,
            plan_ticks=n // SUBSTEPS,
        )
        self.assertAlmostEqual(result["peak_height_mm"], 18)
        self.assertGreater(result["turn_deg"], 40)
        self.assertGreater(result["goal_margin_mm"], 10)
        self.assertEqual(result["min_pad_count"], 5)
        self.assertEqual(result["safety"]["robot_links_reporting"], 66)

    def test_overflight_between_commands(self):
        pos = self.pos.copy()
        pos[643, 0, 2] = 30.001
        with self.assertRaisesRegex(RuntimeError, "height"):
            passage(pos, self.rot, self.ends)

    def test_above_book_under_30(self):
        pos = self.pos.copy()
        pos[:, 0, 2] *= 25 / 18
        with self.assertRaisesRegex(RuntimeError, "above the book"):
            passage(pos, self.rot, self.ends)

    def test_straight_push_and_late_turn(self):
        rot = self.rot.copy()
        rot[:, 0] = np.eye(3)
        with self.assertRaisesRegex(RuntimeError, "No turn"):
            passage(self.pos, rot, self.ends)
        rot[940:1080, 0] = Rotation.from_euler(
            "z", 35 * np.sin(np.linspace(0, np.pi, 140)), degrees=True
        ).as_matrix()
        with self.assertRaisesRegex(RuntimeError, "No turn"):
            passage(self.pos, rot, self.ends)

    def test_obstacle_displacement_even_if_restored(self):
        for idx, name in enumerate(BODIES[1:], 1):
            pos = self.pos.copy()
            pos[501, idx, 0] += 10.01
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, name):
                opening(pos, self.rot)

    def test_widened_gap(self):
        pos = self.pos.copy()
        pos[:, 2, 1] += 9
        with self.assertRaisesRegex(RuntimeError, "straight push"):
            opening(pos, self.rot)

    def test_tail_still_in_gap(self):
        pos = self.pos.copy()
        pos[:, 0, 0] = np.maximum(pos[:, 0, 0], -42)
        with self.assertRaisesRegex(RuntimeError, "fully clear"):
            passage(pos, self.rot, self.ends)

    def test_center_inside_but_foot_outside(self):
        pos = self.pos.copy()
        pos[-400:, 0, 1] -= np.linspace(0, 20, 400)
        self.assertTrue(np.all(abs(pos[-1, 0, :2] - TARGET) < HALF_SIZE))
        with self.assertRaisesRegex(RuntimeError, "outside target"):
            passage(pos, self.rot, self.ends)

    def test_bypass_and_instability(self):
        pos = self.pos.copy()
        pos[:, 0, 1] += 45 * np.sin(np.linspace(0, np.pi, len(pos))) ** 2
        with self.assertRaisesRegex(RuntimeError, "outside the gap"):
            passage(pos, self.rot, self.ends)
        pos = self.pos.copy()
        pos[-100:, 0, 1] -= np.linspace(0, 1, 100)
        with self.assertRaisesRegex(RuntimeError, "settle"):
            passage(pos, self.rot, self.ends)

    def test_forbidden_contact(self):
        for a, b, kind, depth, error in [
            ("right_hand_base_link", "book", "rigid", 0, "touched book"),
            ("tea_box", "Link5_R", "rigid", 0, "touched tea_box"),
            ("right_little_DIP_Link", "tea_box", "soft", 0.1, "touched tea_box"),
            ("desk", "right_index_DIP_Link", "soft", 0, "hit the table"),
            ("Link4_R", "Link4_L", "rigid", 0, "self-collision"),
            ("book", "desk", "rigid", 0.501, "penetration"),
            ("book", "l_piece", "rigid", 0, "L hit book"),
            ("l_piece", "left_thumb_DIP_Link", "soft", 0.2, "Only right"),
        ]:
            with self.subTest(a=a, b=b), self.assertRaisesRegex(RuntimeError, error):
                contacts = [(1, a, b, kind, 0.1, depth), *self.contacts]
                check_contacts(contacts, self.names, self.links, self.held, self.rot)

    def test_reverse_hand_and_high_elbow(self):
        for name, field, value, message in [
            (
                "right_hand_base_link",
                slice(3, 7),
                Rotation.from_euler("y", -90, degrees=True).as_quat(),
                "Palm turned up",
            ),
            ("Link4_R", 2, 1.271, "Elbow height"),
        ]:
            links = self.links.copy()
            links[601, self.names.index(name), field] = value
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, message):
                check_contacts(self.contacts, self.names, links, self.held, self.rot)

    def test_one_missing_grip_substep(self):
        contacts = [c for c in self.contacts if not (c[0] == 510 and "thumb" in c[1])]
        with self.assertRaisesRegex(RuntimeError, "Lost opposing grasp"):
            check_contacts(contacts, self.names, self.links, self.held, self.rot)

    def test_synchronized_tactile(self):
        labels = {"right": [f + "_tip" for f in DIGITS] + ["palm"] * 446}
        rows = []
        for i, action in enumerate(("Hold", "Turn through gap", "Rest", "Release"), 1):
            rows.append(
                {
                    "tick": i,
                    "step": i * 8,
                    "matrix_error": 0,
                    "action": action,
                    "right": {
                        "depth_mm": [1.2 if i < 4 else 0] * 5,
                        "pressure": [0.35 if i < 4 else 0] * 451,
                        "targets": ["/World/Objects/l_piece"],
                    },
                }
            )
        metrics = {"lift_steps": (9, 22)}
        self.assertEqual(verify_mt(rows, labels, metrics, 4)["min_digits"], 5)
        rows[1]["step"] += 8
        with self.assertRaisesRegex(RuntimeError, "sync"):
            verify_mt(rows, labels, metrics, 4)
        rows[1]["step"] -= 8
        for key in ["depth_mm", "pressure"]:
            original = rows[1]["right"][key]
            rows[1]["right"][key] = [*original[:2], 0, 0, 0, *original[5:]]
            with self.assertRaisesRegex(RuntimeError, "multi-finger"):
                verify_mt(rows, labels, metrics, 4)
            rows[1]["right"][key] = original


class TestAssets(unittest.TestCase):
    def test_public_scene_and_materials(self):
        self.assertIs(TASKS[TASK], ExtractL)
        self.assertEqual(ExtractL.robot, "tabletop_revotron")
        self.assertEqual(PAIRS[ExtractL.target], ("l_piece", "l_piece"))
        scene = Usd.Stage.Open(str(MODELS.parent / "scenes" / (TASK + ".usda")))
        stage = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
        self.assertTrue(scene.GetPrimAtPath("/World/Robot/Model/right_hand_base_link"))
        self.assertTrue(scene.GetPrimAtPath("/World/Target"))
        self.assertEqual(
            {p.GetName() for p in stage.GetPseudoRoot().GetChildren()},
            {"Table", "Grip", "Smooth", "Objects"},
        )
        self.assertEqual(
            {p.GetName() for p in stage.GetPrimAtPath("/Objects").GetChildren()}, set(BODIES)
        )
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse()))
        for name, expected in (("Smooth", [0.32, 0.28, 0]), ("Grip", [0.95, 0.85, 0])):
            mat = stage.GetPrimAtPath("/" + name)
            np.testing.assert_allclose(
                [
                    mat.GetAttribute("physics:" + key).Get()
                    for key in ["staticFriction", "dynamicFriction", "restitution"]
                ],
                expected,
            )
        for name, mass in zip(BODIES, MASSES, strict=True):
            root = "/Objects/" + name
            body = stage.GetPrimAtPath(root)
            visible = scene.GetPrimAtPath("/World" + root)
            np.testing.assert_allclose(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(visible).GetLocalTransformation(),
                atol=2e-6,
            )
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), mass)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            expected = (
                {"arm_grip", "arm_sole", "foot_grip", "foot_sole"}
                if name == "l_piece"
                else {"mesh"}
            )
            self.assertEqual({p.GetName() for p in body.GetChildren()}, expected)
            self.assertEqual({p.GetName() for p in visible.GetChildren()}, expected)
            for collider in body.GetChildren():
                key = collider.GetName()
                display = visible.GetChild(key)
                self.assertTrue(collider.HasAPI(UsdPhysics.CollisionAPI))
                self.assertAlmostEqual(
                    collider.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(collider.GetAttribute("physxCollision:restOffset").Get(), 0)
                self.assertEqual(
                    collider.GetAttribute("physics:approximation").Get(),
                    "convexHull" if name == "l_piece" else "convexDecomposition",
                )
                self.assertEqual(
                    str(collider.GetRelationship("material:binding:physics").GetTargets()[0]),
                    "/Grip" if key.endswith("grip") else "/Smooth",
                )
                for field in ["points", "faceVertexIndices", "faceVertexCounts"]:
                    np.testing.assert_array_equal(
                        collider.GetAttribute(field).Get(), display.GetAttribute(field).Get()
                    )
                uv = np.asarray(display.GetAttribute("primvars:st").Get())
                self.assertEqual(uv.shape, (len(display.GetAttribute("points").Get()), 2))
                self.assertTrue(((0 <= uv) & (uv <= 1)).all())
                self.assertEqual(
                    str(display.GetRelationship("material:binding").GetTargets()[0]),
                    "/World/Looks/" + name,
                )
            texture = (
                scene.GetPrimAtPath(f"/World/Looks/{name}/Color").GetAttribute("inputs:file").Get()
            )
            self.assertTrue(Path(texture.resolvedPath).is_file())
            with Image.open(texture.resolvedPath) as image:
                if name != "l_piece":
                    self.assertEqual(image.size, (2048, 2048))
                    self.assertEqual(
                        len(visible.GetChild("mesh").GetAttribute("faceVertexCounts").Get()),
                        {"book": 39140, "tea_box": 42222}[name],
                    )
                image.verify()

    def test_real_gap_and_nonconvex_foot(self):
        initial, (piece, book, tea), width, _ = geometry()
        np.testing.assert_allclose(np.ptp(piece, axis=0), [120, 95, 26], atol=1e-5)
        lower = book + initial[1]
        upper = tea + initial[2]
        a = lower[lower[:, 1].argmax()]
        b = upper[upper[:, 1].argmin()]
        self.assertAlmostEqual(a[0], 0, places=4)
        self.assertAlmostEqual(b[0], 0, places=4)
        gap = b[1] - a[1]
        self.assertAlmostEqual(gap, 87, places=4)
        self.assertLess(width, gap)
        self.assertLess(gap, np.ptp(piece[:, 1]))
        # Both opposing scans have blocking material within the actual lifted
        # piece's vertical band, even after excluding its 2 mm roundovers.
        stage = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))

        def band(j):
            mesh = stage.GetPrimAtPath(f"/World/Objects/{BODIES[j]}/mesh")
            scan = np.asarray(mesh.GetAttribute("points").Get()) * 1000 + initial[j]
            return scan[(scan[:, 2] >= 20) & (scan[:, 2] <= 42), 1]

        self.assertLess(band(2).min() - band(1).max(), np.ptp(piece[:, 1]))


if __name__ == "__main__":
    unittest.main()
