"""Adversarial 480 Hz traces and asset checks for the single-grasp bottle transfer."""

import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, MoveBottles
from revobench.tabletop.verify_bottles import (
    BASIS,
    BODIES,
    DIGITS,
    FRICTION,
    GOAL,
    MASSES,
    MODELS,
    ORIGIN,
    REST,
    START,
    SUBSTEPS,
    TASK,
    grasp,
    reporting_names,
    transit,
    verify,
    verify_mt,
)


def fixture():
    # Half a second at rest, one lift, a traverse, a descent and a free rest.
    n = 1920
    pos = np.tile(START, (n, 1, 1))
    pos[240:360, :2, 2] = np.linspace(0.2, 60, 120)[:, None]
    pos[360:720, :2, 2] = 60
    pos[360:720, :2, 0] = np.linspace(0, GOAL, 360)[:, None]
    pos[720:, :2, 0] = GOAL
    pos[720:840, :2, 2] = np.linspace(60, 3.4, 120)[:, None]
    pos[840:, :2, 2] = 3.4
    rot = np.tile(np.eye(3), (n, 3, 1, 1))
    names = sorted(reporting_names())
    links = np.zeros((n, len(names), 7))
    links[:, :, 6] = 1
    for side in "LR":
        links[:, names.index(f"Link4_{side}"), 2] = 1.05
    palm = links[:, names.index("right_hand_base_link")]
    palm[:, 3:] = Rotation.from_matrix(
        BASIS @ np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    ).as_quat()
    palm[:, :3] = [0.4, 0.36, 1.1]
    palm[239:841, :3] = ORIGIN + (pos[239:841, 0] + [0, -70, 160]) @ BASIS.T * 0.001
    contacts = []
    for step in range(1, n + 1):
        contacts.append((step, "plate", "desk", "rigid", 4, 0, 0, 0, ORIGIN[2], 0, 0, 1))
        for i, body in enumerate(BODIES[:2]):
            x, y, z = ORIGIN + BASIS @ pos[step - 1, i] / 1000
            if step <= 240 or step > 840:
                support = "desk" if step <= 240 else "plate"
                contacts.append(
                    (step, body, support, "rigid", 9.81 * MASSES[i], 0, x, y, z, 0, 0, 1)
                )
            else:
                for finger in ["thumb"] if i == 0 else ["middle", "ring"]:
                    link = f"right_{finger}_DIP_Link"
                    contacts.append(
                        (step, link, body, "soft", 1, 1.2, x, y, z + 0.03, 0, 1 if i else -1, 0)
                    )
        if 240 < step <= 840:
            contacts.append((step, "perfume", "oil", "rigid", 1, 0.02, x, y, z + 0.03, 0, 1, 0))
    return pos, rot, names, links, contacts


class TestCarry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pos, cls.rot, cls.names, cls.links, cls.contacts = fixture()
        cls.height, cls.metrics = transit(cls.pos, cls.rot)

    def audit(self, contacts=None, links=None):
        return grasp(
            self.contacts if contacts is None else contacts,
            self.links if links is None else links,
            self.names,
            self.pos,
            self.height,
        )

    def test_one_continuous_grasp(self):
        n = len(self.pos)
        poses = np.empty((n, 3, 7))
        poses[:, :, :3] = ORIGIN + self.pos @ BASIS.T / 1000
        poses[:, :, 3:] = Rotation.from_matrix(BASIS).as_quat()
        result = verify(
            poses=poses,
            links=self.links,
            names=self.names,
            contacts=self.contacts,
            masses=MASSES,
            materials=[[[*pair, 0]] for pair in FRICTION],
            plan_ticks=n // SUBSTEPS,
            steps=n,
        )
        self.assertEqual(result["lift_steps"], [241, 840])
        self.assertEqual(result["min_pad_count"], 3)
        np.testing.assert_allclose(result["distance_mm"], [232, 232])
        self.assertAlmostEqual(result["shared_peak_mm"], 60)
        self.assertEqual(result["safety"]["robot_links_reporting"], 66)

    def test_left_assistance_at_any_step(self):
        for body in BODIES:
            extra = (5, "left_thumb_DIP_Link", body, "soft", 0.2, 0.3, 0, 0, 0, 0, 1, 0)
            with self.subTest(body=body), self.assertRaisesRegex(RuntimeError, "Only right"):
                self.audit([*self.contacts, extra])

    def test_one_missing_substep_or_opposing_digit(self):
        for name in ("right_thumb_DIP_Link", "right_middle_DIP_Link", "right_ring_DIP_Link"):
            incomplete = [row for row in self.contacts if row[:2] != (601, name)]
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "opposing"):
                self.audit(incomplete)

    def test_sequential_lifts(self):
        # Both independent transfers end with a full rest, but never overlap in air.
        pos = np.concatenate([self.pos, np.repeat(self.pos[-1:], 650, axis=0)])
        pos[:, 1] = self.pos[np.maximum(0, np.arange(len(pos)) - 650), 1]
        rot = np.broadcast_to(np.eye(3), (len(pos), 3, 3, 3))
        with self.assertRaisesRegex(RuntimeError, "30 mm shared lift"):
            transit(pos, rot)
        early = (321, "oil", "desk", "rigid", 0.4, 0, 0, 0, ORIGIN[2], 0, 0, 1)
        with self.assertRaisesRegex(RuntimeError, "Interrupted|Separate"):
            self.audit([*self.contacts, early])

    def test_insufficient_clearance(self):
        pos = self.pos.copy()
        pos[:, 1, 2] = np.minimum(pos[:, 1, 2], 29.99)
        with self.assertRaisesRegex(RuntimeError, "30 mm"):
            transit(pos, self.rot)

    def test_drop_and_regrasp(self):
        pos = self.pos.copy()
        pos[480:600, 0, 2] = np.abs(np.arange(-60, 60))
        with self.assertRaisesRegex(RuntimeError, "continuous|Discontinuous"):
            transit(pos, self.rot)

    def test_short_carry(self):
        pos = self.pos.copy()
        pos[360:720, 0, 0] = np.linspace(0, -199.9, 360)
        pos[720:790, 0, 0] = -199.9
        pos[790:841, 0, 0] = np.linspace(-199.9, GOAL, 51)
        with self.assertRaisesRegex(RuntimeError, "200 mm"):
            transit(pos, self.rot)

    def test_tilt_and_rim(self):
        rot = self.rot.copy()
        rot[-1, 1] = Rotation.from_euler("x", 10.01, degrees=True).as_matrix()
        with self.assertRaisesRegex(RuntimeError, "tipped"):
            transit(self.pos, rot)
        pos = self.pos.copy()
        pos[360:720, 1, 1] += np.linspace(0, 110, 360)
        pos[720:, 1, 1] += 110
        with self.assertRaisesRegex(RuntimeError, "outside plate"):
            transit(pos, self.rot)

    def test_support_and_duration(self):
        short = [
            row for row in self.contacts if row[:3] != (len(self.pos) - REST + 1, "oil", "plate")
        ]
        with self.assertRaisesRegex(RuntimeError, "plate support"):
            self.audit(short)
        pos = self.pos.copy()
        pos[-REST, 1, 0] += 0.51
        with self.assertRaisesRegex(RuntimeError, "two seconds"):
            transit(pos, self.rot)
        links = self.links.copy()
        links[-REST, self.names.index("right_hand_base_link"), 2] -= 0.08
        with self.assertRaisesRegex(RuntimeError, "Withdraw"):
            self.audit(links=links)

    def test_sideways_contact_is_not_support(self):
        edge = [
            (*row[:9], 1, 0, 0) if row[:3] == (1500, "perfume", "plate") else row
            for row in self.contacts
        ]
        with self.assertRaisesRegex(RuntimeError, "plate support"):
            self.audit(edge)

    def test_no_underhand_or_reversed_web(self):
        bottom = [
            (*row[:8], ORIGIN[2] + 0.06, 0, 0, -1)
            if row[:2] == (601, "right_thumb_DIP_Link")
            else row
            for row in self.contacts
        ]
        with self.assertRaisesRegex(RuntimeError, "opposing"):
            self.audit(bottom)
        links = self.links.copy()
        links[400, self.names.index("right_hand_base_link"), 3:] = Rotation.from_matrix(
            BASIS @ np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
        ).as_quat()
        with self.assertRaisesRegex(RuntimeError, "Thumb web"):
            self.audit(links=links)

    def test_palm_up_and_rigid_penetration(self):
        links = self.links.copy()
        links[400, self.names.index("right_hand_base_link"), 3:] = Rotation.from_euler(
            "y", -75, degrees=True
        ).as_quat()
        with self.assertRaisesRegex(RuntimeError, "Palm turned up"):
            self.audit(links=links)
        extra = (501, "perfume", "oil", "rigid", 0.2, 0.501, 0, 0, 0, 0, 1, 0)
        with self.assertRaisesRegex(RuntimeError, "Rigid penetration"):
            self.audit([*self.contacts, extra])


class TestTactile(unittest.TestCase):
    def setUp(self):
        self.regions = {"right": [d + "_tip" for d in DIGITS] + ["palm"] * 446}
        self.rows = []
        for i in range(1, 8):
            row = {"tick": i, "step": i * SUBSTEPS, "matrix_error": 0, "surface_error_mm": 0}
            for side in ("left", "right"):
                depth = [2, 0, 1, 1, 0] if side == "right" and 2 <= i <= 6 else [0] * 5
                row[side] = {
                    "targets": ["/World/Objects/perfume", "/World/Objects/oil"],
                    "depth_mm": depth,
                    "pressure": depth + [0] * 446,
                }
            self.rows.append(row)

    def audit(self):
        return verify_mt(self.rows, self.regions, {"lift_steps": [17, 47]}, 7)

    def test_both_modalities_required_for_each_digit(self):
        self.assertEqual(self.audit()["min_digits"], 3)
        for field in ("pressure", "depth_mm"):
            with self.subTest(field=field):
                self.rows[3]["right"][field][2] = 0
                with self.assertRaisesRegex(RuntimeError, "multi-finger"):
                    self.audit()
                self.rows[3]["right"][field][2] = 1

    def test_left_sensor_must_be_clear(self):
        self.rows[4]["left"]["pressure"][0] = 0.1
        with self.assertRaisesRegex(RuntimeError, "Left MT contact"):
            self.audit()

    def test_wrong_body_or_late_frame(self):
        self.rows[1]["right"]["targets"].pop()
        with self.assertRaisesRegex(RuntimeError, "targets"):
            self.audit()
        self.rows[1]["right"]["targets"].append("/World/Objects/oil")
        self.rows[2]["step"] += SUBSTEPS
        with self.assertRaisesRegex(RuntimeError, "sync"):
            self.audit()


class TestScene(unittest.TestCase):
    def test_independent_meshes(self):
        self.assertIs(TASKS[TASK], MoveBottles)
        self.assertEqual(MoveBottles.robot, "tabletop_revotron")
        self.assertEqual(PAIRS[MoveBottles.target], (BODIES[:2], BODIES[:2]))
        visual = Usd.Stage.Open(str(MODELS.parent / "scenes" / f"{TASK}.usda"))
        physics = Usd.Stage.Open(str(MODELS / f"{TASK}_physics.usdc"))
        for cam in ("Overview", "Detail", "Profile", "Grasp"):
            self.assertTrue(visual.GetPrimAtPath("/World/" + cam).IsA(UsdGeom.Camera))
        self.assertTrue(visual.GetPrimAtPath("/World/Robot/Model/right_hand_base_link"))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in physics.Traverse()))
        self.assertEqual(
            {p.GetName() for p in physics.GetPrimAtPath("/Objects").GetChildren()}, set(BODIES)
        )
        self.assertEqual(
            {p.GetName() for p in physics.GetPseudoRoot().GetChildren()},
            {"Table", "Objects", "Bottle", "Ceramic"},
        )
        for i, name in enumerate(BODIES):
            path = "/Objects/" + name
            obj = physics.GetPrimAtPath(path)
            shown = visual.GetPrimAtPath("/World" + path)
            self.assertTrue(obj.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertTrue(obj.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(obj.GetAttribute("physics:kinematicEnabled").Get())
            self.assertAlmostEqual(obj.GetAttribute("physics:mass").Get(), MASSES[i])
            self.assertEqual(obj.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(obj.GetAttribute("physxContactReport:threshold").Get(), 0)
            pose = np.asarray(UsdGeom.Xformable(obj).GetLocalTransformation())
            np.testing.assert_allclose(
                pose, UsdGeom.Xformable(shown).GetLocalTransformation(), atol=1e-6
            )
            np.testing.assert_allclose((pose[3, :3] - ORIGIN) @ BASIS * 1000, START[i], atol=1e-6)
            self.assertEqual(
                {p.GetName() for p in shown.GetChildren()}, {p.GetName() for p in obj.GetChildren()}
            )
            faces, vertices = 0, []
            for piece in obj.GetChildren():
                original = shown.GetChild(piece.GetName())
                self.assertTrue(piece.HasAPI(UsdPhysics.CollisionAPI))
                self.assertTrue(piece.GetAttribute("physics:collisionEnabled").Get())
                self.assertAlmostEqual(
                    piece.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(piece.GetAttribute("physxCollision:restOffset").Get(), 0)
                self.assertEqual(
                    piece.GetAttribute("physics:approximation").Get(),
                    "convexHull" if i == 2 else "convexDecomposition",
                )
                material = physics.GetPrimAtPath(
                    piece.GetRelationship("material:binding:physics").GetTargets()[0]
                )
                np.testing.assert_allclose(
                    [
                        material.GetAttribute("physics:" + key).Get()
                        for key in ("staticFriction", "dynamicFriction", "restitution")
                    ],
                    [*FRICTION[i], 0],
                )
                for attr in ("points", "faceVertexCounts", "faceVertexIndices"):
                    np.testing.assert_array_equal(
                        piece.GetAttribute(attr).Get(), original.GetAttribute(attr).Get()
                    )
                v = np.asarray(original.GetAttribute("points").Get())
                vertices.append(v)
                faces += len(original.GetAttribute("faceVertexCounts").Get())
                self.assertEqual(np.shape(original.GetAttribute("primvars:st").Get()), (len(v), 2))
                self.assertEqual(
                    str(original.GetRelationship("material:binding").GetTargets()[0]),
                    "/World/Looks/" + name,
                )
            self.assertEqual(faces, (120000, 37644, 16384)[i])
            sizes = [
                [43.2315, 38.5717, 65.4774],
                [34.6664, 23.3064, 95.9704],
                [238.818, 239.692, 24.532],
            ]
            np.testing.assert_allclose(
                np.ptp(np.vstack(vertices), axis=0) * 1000, sizes[i], atol=0.001
            )
            texture = (
                visual.GetPrimAtPath(f"/World/Looks/{name}/Color").GetAttribute("inputs:file").Get()
            )
            self.assertTrue(Path(texture.resolvedPath).is_file())
            with Image.open(texture.resolvedPath) as image:
                self.assertEqual(image.size, (4096, 4096) if i == 2 else (2048, 2048))
                image.verify()


if __name__ == "__main__":
    unittest.main()
