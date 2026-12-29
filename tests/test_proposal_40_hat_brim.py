"""Offline acceptance and negative cases for the real-scan cap handover."""

import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, RegripHat
from revobench.tabletop.verify_hat import (
    BODIES,
    DESK,
    DIGITS,
    HZ,
    MASSES,
    MATERIALS,
    MODELS,
    SIDES,
    SUBSTEPS,
    TASK,
    check_regions,
    check_scans,
    geometry,
    reporting_names,
    sequence,
    verify,
    verify_mt,
)


def episode():
    """An ideal observation stream with positions taken from both scan surfaces."""
    n = 2240
    initial, _, surface = geometry()
    names = sorted(reporting_names())
    step = np.arange(n)
    pos = np.tile(initial[:, :3, 3], (n, 1, 1))
    pos[:, 0, 2] = np.interp(step, [200, 520, 1300, 1650, 1720], [pos[0, 0, 2], 160, 160, 14, 0.1])
    rot = np.tile(initial[:, :3, :3], (n, 1, 1, 1))
    axis = Rotation.from_matrix(rot[0, 0]).as_rotvec()
    u = np.clip((step - 880) / 400, 0, 1)
    rot[:, 0] = Rotation.from_rotvec((1 - u[:, None]) * axis).as_matrix()
    poses = np.empty((n, 2, 7))
    poses[:, :, :3] = DESK + pos / 1000
    poses[:, :, 3:] = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat().reshape(n, 2, 4)
    links = np.zeros((n, 66, 7))
    links[:, :, 6] = 1
    for arm in ("Link4_L", "Link4_R"):
        links[:, names.index(arm), 2] = 1.08
    contacts = []
    samples = [
        [[-17, -75, 18], [-5, -95, 17], [-29, -56, 22]],
        [[1, -47, 45], [-35, 79, 44], [-10, 90, 44]],
    ]
    for i, (a, b) in enumerate([(126, 860), (620, 1740)]):
        side = SIDES[i]
        palm = names.index(side + "_hand_base_link")
        links[:, palm, :3] = [-0.4 if i == 0 else 0.4, 0.32, 1.1]
        angles = [-90, 60] if side == "left" else [0, 90]
        links[:, palm, 3:] = Rotation.from_euler("xy", angles, degrees=True).as_quat()
        for j, point in enumerate(samples[i]):
            link = side + "_" + DIGITS[j] + "_DIP_Link"
            local = surface.data[surface.query(point)[1]]
            world = poses[:, 0, :3] + rot[:, 0] @ local / 1000
            axis = 2 if side == "left" else 1
            offset = (-0.012 if j == 0 else 0.012) * rot[:, 0, :, axis]
            links[:, names.index(link), :3] = world + offset
            contacts.extend((t + 1, "cap", link, "soft", 0.5, 1, *world[t]) for t in range(a, b))
    for t in range(n):
        contacts.append((t + 1, "desk", "notebook", "rigid", 2.2, 0, 0, 0, 0))
        if t <= 200 or t >= 1720:
            contacts.append((t + 1, "desk", "cap", "rigid", 0.78, 0, 0, 0, 0))
    return (
        {
            "poses": poses,
            "links": links,
            "names": names,
            "contacts": contacts,
            "masses": MASSES,
            "materials": [[m] for m in MATERIALS],
            "steps": n,
            "plan_ticks": n // SUBSTEPS,
        },
        pos,
        rot,
    )


class TestHandover(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace, cls.pos, cls.rot = episode()
        cls.low, cls.up, cls.heading, _ = check_scans(cls.pos, cls.rot)

    def setUp(self):
        self.desk = np.ones((len(self.pos), 2))
        self.desk[201:1720, 0] = 0
        self.touch = np.zeros_like(self.desk, bool)
        self.touch[126:860, 0] = True
        self.touch[620:1740, 1] = True
        self.grip = self.touch.copy()

    def audit(self):
        return sequence(self.desk, self.touch, self.grip, self.low, self.up, self.heading)

    def test_native_trace_contract(self):
        result = verify(**self.trace)
        self.assertEqual(result["safety"]["robot_links_reporting"], 66)
        self.assertAlmostEqual(result["overlap_s"], 240 / HZ)
        np.testing.assert_allclose(result["posture"]["left"]["pinch_web_z_range"], [0.5, 0.5])
        self.assertGreater(result["right_only_turn_deg"], 90)
        self.assertGreaterEqual(result["settled_s"], 1)

    def test_regions_use_real_local_positions(self):
        xyz = np.array([[-17, -75, 19], [1, -47, 45]])
        hands = np.array([0, 1])
        digits = np.zeros(2)
        check_regions(xyz, hands, digits)
        with self.assertRaisesRegex(RuntimeError, "visor"):
            check_regions(xyz[::-1], hands, digits)
        with self.assertRaisesRegex(RuntimeError, "crown"):
            check_regions(xyz[[0, 0]], hands, digits)
        xyz[0] = [0, -80, 0]
        with self.assertRaisesRegex(RuntimeError, "surface"):
            check_regions(xyz, hands, digits)

    def test_crown_first_or_only(self):
        self.touch[120:620, 1] = True
        with self.assertRaisesRegex(RuntimeError, "visor lift"):
            self.audit()
        self.touch[:, 0] = False
        with self.assertRaisesRegex(RuntimeError, "visor lift"):
            self.audit()

    def test_same_face_pinch_or_inside_crown(self):
        for side, axis in [("left", 2), ("right", 1)]:
            with self.subTest(side=side):
                links = self.trace["links"].copy()
                slot = self.trace["names"].index(side + "_thumb_DIP_Link")
                links[735, slot, :3] += 0.024 * self.rot[735, 0, :, axis]
                with self.assertRaisesRegex(RuntimeError, "Wrong side"):
                    verify(**{**self.trace, "links": links})

    def test_no_handover(self):
        self.touch[620:860, 1] = False
        self.grip[:] = self.touch
        with self.assertRaisesRegex(RuntimeError, "airborne"):
            self.audit()

    def test_intermittent_support(self):
        self.grip[1000, 1] = False
        with self.assertRaisesRegex(RuntimeError, "Lost grasp"):
            self.audit()

    def test_table_contact_between_control_ticks(self):
        self.desk[727, 0] = 0.12
        with self.assertRaisesRegex(RuntimeError, "returned to desk"):
            self.audit()
        self.reject_contact("desk", "cap", 0, 0.05, "touched desk")

    def reject_contact(self, a, b, force, depth, message):
        extra = (728, a, b, "rigid", force, depth, 0, 0, 0)
        with self.assertRaisesRegex(RuntimeError, message):
            verify(**{**self.trace, "contacts": self.trace["contacts"] + [extra]})

    def test_robot_and_desk_safety(self):
        self.reject_contact("Link4_L", "Link4_R", 1, 0, "self-collision")
        self.reject_contact("Link4_L", "desk", 1, 0, "hit the table")
        self.reject_contact("notebook", "desk", 1, 0.51, "Rigid penetration")
        self.reject_contact("notebook", "desk", 1, np.nan, "Invalid contact")
        self.reject_contact("cap", "notebook", 1, 0, "Contact with notebook")
        self.reject_contact("Link4_L", "notebook", 1, 0, "Contact with notebook")
        links = self.trace["links"].copy()
        links[777, self.trace["names"].index("Link4_L"), 2] = 1.271
        with self.assertRaisesRegex(RuntimeError, "Elbow height"):
            verify(**{**self.trace, "links": links})

    def test_turn_with_two_hands(self):
        self.touch[860:1210, 0] = True
        with self.assertRaisesRegex(RuntimeError, "alone"):
            self.audit()
        links = self.trace["links"].copy()
        links[880:1280, self.trace["names"].index("left_hand_base_link"), :3] = self.trace["poses"][
            880:1280, 0, :3
        ]
        with self.assertRaisesRegex(RuntimeError, "still near cap"):
            verify(**{**self.trace, "links": links})

    def test_each_orientation_and_landing(self):
        for field in ("up", "heading"):
            for t in (1720, -1):
                with self.subTest(field=field, t=t):
                    angle = getattr(type(self), field).copy()
                    setattr(self, field, angle)
                    angle[t] = 15
                    self.audit()
                    angle[t] = 15.001
                    with self.assertRaisesRegex(RuntimeError, "opening|Visor"):
                        self.audit()
                    delattr(self, field)

    def test_short_settle_or_no_release(self):
        self.desk[-HZ, 0] = 0
        with self.assertRaisesRegex(RuntimeError, "one second"):
            self.audit()
        self.desk[-HZ, 0] = 1
        self.touch[-1, 1] = True
        with self.assertRaisesRegex(RuntimeError, "one second"):
            self.audit()

    def test_notebook_overlap_and_restored_displacement(self):
        pos = self.pos.copy()
        pos[-1, 0, :2] = pos[-1, 1, :2]
        with self.assertRaisesRegex(RuntimeError, "overlaps"):
            check_scans(pos, self.rot)
        pos = self.pos.copy()
        pos[621, 1, 1] += 1
        with self.assertRaisesRegex(RuntimeError, "Notebook moved"):
            check_scans(pos, self.rot)

    def test_forbidden_wrist_roll(self):
        for side, t in [("left", 735), ("right", 1145)]:
            links = self.trace["links"].copy()
            links[t, self.trace["names"].index(side + "_hand_base_link"), 3:] = Rotation.from_euler(
                "y", -90, degrees=True
            ).as_quat()
            with self.assertRaisesRegex(RuntimeError, "turned up"):
                verify(**{**self.trace, "links": links})

    def test_left_thumb_web_down(self):
        links = self.trace["links"].copy()
        slot = self.trace["names"].index("left_hand_base_link")
        # Keep the palm down. A single bad 480 Hz sample between Viewer
        # ticks must fail on approach, during handover or after withdrawal.
        for t in (89, 734, 1802):
            with self.subTest(step=t + 1):
                links[t, slot, 3:] = Rotation.from_euler("xy", [90, 60], degrees=True).as_quat()
                with self.assertRaisesRegex(RuntimeError, "Left thumb web points down"):
                    verify(**{**self.trace, "links": links})
                links[t, slot] = self.trace["links"][t, slot]

    def test_left_thumb_web_must_rise_before_lift(self):
        links = self.trace["links"].copy()
        slot = self.trace["names"].index("left_hand_base_link")
        links[126, slot, 3:] = Rotation.from_euler("xy", [-90, 80], degrees=True).as_quat()
        with self.assertRaisesRegex(RuntimeError, "too low during visor pinch"):
            verify(**{**self.trace, "links": links})

    def test_mt_is_simultaneous_and_synchronized(self):
        result = self.audit()
        labels = [f + "_tip" for f in DIGITS] + ["palm"] * 446
        regions = {side: labels for side in SIDES}
        rows = []
        for tick, active in enumerate(self.grip[SUBSTEPS - 1 :: SUBSTEPS], 1):
            row = {"tick": tick, "step": tick * SUBSTEPS, "matrix_error": 0}
            for side, enabled in zip(SIDES, active):
                row[side] = {
                    "targets": ["/World/Objects/cap"],
                    "depth_mm": [1.5 * enabled] * 3 + [0] * 2,
                    "pressure": [0.2 * enabled] * 3 + [0] * 448,
                }
            rows.append(row)
        self.assertIn("overlap_ticks", verify_mt(rows, regions, result, len(rows)))
        rows[80]["right"]["targets"] = ["/World/Objects/notebook"]
        with self.assertRaisesRegex(RuntimeError, "track the cap"):
            verify_mt(rows, regions, result, len(rows))
        rows[80]["right"]["targets"] = ["/World/Objects/cap"]
        for row in rows[:108]:
            row["right"]["depth_mm"][1] = 0
        with self.assertRaisesRegex(RuntimeError, "No simultaneous MT"):
            verify_mt(rows, regions, result, len(rows))
        for row in rows[:108]:
            row["right"]["depth_mm"][1] = row["right"]["depth_mm"][0]
        rows[73]["left"]["pressure"][2] = 0
        with self.assertRaisesRegex(RuntimeError, "three-finger"):
            verify_mt(rows, regions, result, len(rows))
        rows[73]["step"] += 8
        with self.assertRaisesRegex(RuntimeError, "sync"):
            verify_mt(rows, regions, result, len(rows))


class TestScans(unittest.TestCase):
    def test_registration(self):
        self.assertIs(TASKS[TASK], RegripHat)
        self.assertEqual(PAIRS[RegripHat.target], ("cap", "cap"))
        self.assertEqual(RegripHat.actions, ("Regrip and turn",))
        self.assertEqual(RegripHat.robot, "tabletop_revotron")

    def test_visual_and_contact_layers(self):
        display = Usd.Stage.Open(str(MODELS.parent / "scenes" / f"{TASK}.usda"))
        stage = Usd.Stage.Open(str(MODELS / f"{TASK}_physics.usdc"))
        self.assertFalse(any(prim.IsA(UsdPhysics.Joint) for prim in stage.Traverse()))
        self.assertEqual(
            {p.GetName() for p in stage.GetPrimAtPath("/Objects").GetChildren()}, set(BODIES)
        )
        for camera in ("Overview", "Profile", "Pinch", "Transfer", "Finish"):
            self.assertTrue(display.GetPrimAtPath("/World/" + camera).IsA(UsdGeom.Camera))
        for i, name in enumerate(BODIES):
            root = stage.GetPrimAtPath("/Objects/" + name)
            visible = display.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(root.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(root.GetAttribute("physics:kinematicEnabled").Get())
            self.assertEqual(root.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(root.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertAlmostEqual(root.GetAttribute("physics:mass").Get(), MASSES[i])
            np.testing.assert_array_equal(
                UsdGeom.Xformable(root).GetLocalTransformation(),
                UsdGeom.Xformable(visible).GetLocalTransformation(),
            )
            self.assertEqual(root.GetChildrenNames(), visible.GetChildrenNames())
            faces = 0
            textures = set()
            for shape in root.GetChildren():
                mesh = visible.GetChild(shape.GetName())
                self.assertTrue(shape.HasAPI(UsdPhysics.CollisionAPI))
                self.assertTrue(shape.GetAttribute("physics:collisionEnabled").Get())
                self.assertEqual(
                    shape.GetAttribute("physics:approximation").Get(),
                    "convexHull" if shape.GetName().startswith("edge_") else "convexDecomposition",
                )
                self.assertAlmostEqual(
                    shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(shape.GetAttribute("physxCollision:restOffset").Get(), 0)
                material = shape.GetRelationship("material:binding:physics").GetTargets()[0]
                surface = stage.GetPrimAtPath(material)
                np.testing.assert_allclose(
                    [
                        surface.GetAttribute("physics:" + k).Get()
                        for k in ("staticFriction", "dynamicFriction", "restitution")
                    ],
                    MATERIALS[i],
                )
                for key in ("points", "faceVertexCounts", "faceVertexIndices"):
                    np.testing.assert_array_equal(
                        shape.GetAttribute(key).Get(), mesh.GetAttribute(key).Get()
                    )
                faces += len(mesh.GetAttribute("faceVertexCounts").Get())
                st = np.asarray(mesh.GetAttribute("primvars:st").Get())
                self.assertEqual(st.shape, (len(mesh.GetAttribute("points").Get()), 2))
                self.assertTrue(np.isfinite(st).all())
                normals = np.asarray(mesh.GetAttribute("normals").Get())
                self.assertEqual(normals.shape, (len(st), 3))
                np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
                mat = mesh.GetRelationship("material:binding").GetTargets()[0]
                material = display.GetPrimAtPath(mat)
                surface = material.GetChild("Surface")
                self.assertAlmostEqual(surface.GetAttribute("inputs:roughness").Get(), 0.85)
                path = material.GetChild("Color").GetAttribute("inputs:file").Get()
                textures.add(Path(path.resolvedPath))
            self.assertEqual(faces, (134830, 39138)[i])
            self.assertEqual(len(textures), (2, 1)[i])
            for path in textures:
                size = 3072 if path.stem.endswith("_cap_1") else (1024, 2048)[i]
                with Image.open(path) as image:
                    self.assertEqual(image.size, (size, size))
                    image.verify()


if __name__ == "__main__":
    unittest.main()
