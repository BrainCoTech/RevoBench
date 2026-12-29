"""Scan integrity and adversarial measurements for the two real contact windows."""

import unittest

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, StampNotebook
from revobench.tabletop.stamp_ink import (
    INK_RGB,
    MIN_FORCE_N,
    PAGE_MM,
    PAGE_SIZE,
    PX,
    Ink,
    pixels,
)
from revobench.tabletop.verify_stamp import (
    BASIS,
    BODIES,
    COVER,
    DIGITS,
    FRICTION,
    HZ,
    MASSES,
    MODELS,
    ORIGIN,
    REST,
    START,
    SUBSTEPS,
    TARGETS,
    TASK,
    impressions,
    verify,
    verify_mt,
)


def trace():
    """Absolute poses, reports and unassisted free rest, with no phase labels."""
    robot = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    names = sorted(
        p.GetName()
        for p in robot.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )
    n = 3200
    pos = np.tile(START, (n, 1, 1))
    pos[:, :, 2] = 0
    a, b = START[1, 0] + TARGETS[:, 0]
    keys = [0, 240, 350, 550, 640, 879, 960, 1120, 1200, 1439, 1520, 1850, 1980, n]
    pos[:, 0, 0] = np.interp(np.arange(n), keys, [0, 0, 0, a, a, a, a, b, b, b, b, 0, 0, 0])
    pos[:, 0, 2] = np.interp(
        np.arange(n), keys, [0, 0, 65, 65, COVER, COVER, 65, 65, COVER, COVER, 65, 65, 0, 0]
    )
    poses = np.empty((n, 2, 7))
    poses[:, :, :3] = ORIGIN + pos @ BASIS.T / 1000
    poses[:, :, 3:] = Rotation.from_matrix(BASIS).as_quat()
    links = np.zeros((n, len(names), 7))
    links[:, :, 6] = 1
    for side in "LR":
        links[:, names.index(f"Link4_{side}"), 2] = 1.03
    palm = links[:, names.index("right_hand_base_link")]
    palm[:, 3:] = Rotation.from_matrix(
        BASIS @ np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    ).as_quat()
    palm[:, :3] = [0.4, 0.35, 1.12]
    palm[241:1980, :3] = poses[241:1980, 0, :3] + [0, -0.07, 0.2]
    contacts = []
    for i, (stamp, book) in enumerate(poses[:, :, :3]):
        contacts.append(
            (i + 1, "notebook", "desk", "scan_0", "mesh", "rigid", 4, 0, *book, 0, 0, 1)
        )
        if i <= 240 or i >= 1980:
            contacts.append(
                (i + 1, "stamp", "desk", "scan_0", "mesh", "rigid", 0.57, 0, *stamp, 0, 0, 1)
            )
        else:
            for digit in ("thumb", "middle", "ring"):
                contacts.append(
                    (
                        i + 1,
                        f"right_{digit}_DIP_Link",
                        "stamp",
                        "pad",
                        "scan_5",
                        "soft",
                        0.6,
                        1,
                        *(stamp + [0, 0, 0.078]),
                        0,
                        1,
                        0,
                    )
                )
        if 640 <= i < 880:
            contacts.append(
                (i + 1, "stamp", "notebook", "scan_0", "scan_0", "rigid", 1, 0, *stamp, 0, 0, 1)
            )
        if 1200 <= i < 1440:
            contacts.append(
                (i + 1, "notebook", "stamp", "scan_0", "scan_0", "rigid", 1, 0, *stamp, 0, 0, -1)
            )
    return {
        "poses": poses,
        "links": links,
        "names": names,
        "contacts": contacts,
        "masses": MASSES,
        "materials": [[[*f, 0]] for f in FRICTION],
        "plan_ticks": n // SUBSTEPS,
        "steps": n,
    }


class TestStamp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = trace()

    def setUp(self):
        n = self.data["steps"]
        self.local = (self.data["poses"][:, 0, :3] - self.data["poses"][:, 1, :3]) @ BASIS * 1000
        self.rotation = np.tile(np.eye(3), (n, 1, 1))
        self.press = np.zeros(n)
        self.press[640:880] = self.press[1200:1440] = 1

    def evaluate(self):
        return impressions(self.local, self.rotation, self.press)

    def test_two_ordered_presses_and_free_rest(self):
        result = verify(**self.data)
        self.assertEqual(result["lift_steps"], [242, 1980])
        self.assertEqual([e["duration_s"] for e in result["impressions"]], [0.5, 0.5])
        self.assertEqual(result["safety"]["robot_links_reporting"], 66)
        self.assertAlmostEqual(result["separation_mm"], 65 - COVER)
        self.assertEqual(result["rest_seconds"], 2)
        for event in result["impressions"]:
            self.assertAlmostEqual(event["ink_coverage"], 1, places=5)
            self.assertAlmostEqual(event["ghost_ratio"], 0, places=5)
            self.assertGreater(event["ink_pixels"], 20000)

    def test_partial_contact_within_pose_limits(self):
        self.rotation[640:880] = Rotation.from_euler("y", 1, degrees=True).as_matrix()
        self.local[640:880, 2] += 0.5
        with self.assertRaisesRegex(RuntimeError, "Incomplete ink"):
            self.evaluate()

    def test_substep_ghost_below_two_mm_slip_limit(self):
        # A brief slide can spoil the lettering even within the travel budget.
        self.local[730, 1] += 1.0
        with self.assertRaisesRegex(RuntimeError, "Ghost"):
            self.evaluate()

    def test_missing_live_ink(self):
        with self.assertRaisesRegex(RuntimeError, "Viewer ink"):
            impressions(self.local, self.rotation, self.press, Ink().mask)

    def test_position_miss_even_on_one_substep(self):
        self.local[721, 1] += 5.001
        with self.assertRaisesRegex(RuntimeError, "5 mm"):
            self.evaluate()

    def test_wrong_order(self):
        self.local[:, 0] *= -1
        with self.assertRaisesRegex(RuntimeError, "5 mm"):
            self.evaluate()

    def test_yaw_miss(self):
        self.rotation[1200:1440] = Rotation.from_euler("z", -10.01, degrees=True).as_matrix()
        with self.assertRaisesRegex(RuntimeError, "Yaw"):
            self.evaluate()

    def test_short_long_and_interrupted(self):
        for count in (int(0.3 * HZ) - 1, int(0.8 * HZ) + 1):
            self.press[:1100] = 0
            self.press[640 : 640 + count] = 1
            with self.subTest(count=count), self.assertRaisesRegex(RuntimeError, "duration"):
                self.evaluate()
        self.press[733] = 0
        with self.assertRaisesRegex(RuntimeError, "continuous"):
            self.evaluate()

    def test_slip_including_out_and_back(self):
        self.local[680, 1] -= 1.01
        self.local[810, 1] += 1.01
        with self.assertRaisesRegex(RuntimeError, "slip"):
            self.evaluate()

    def test_twisting_a_stationary_center_and_sideways_withdrawal(self):
        self.rotation[790:880] = Rotation.from_euler("z", 5, degrees=True).as_matrix()
        with self.assertRaisesRegex(RuntimeError, "slip"):
            self.evaluate()
        self.rotation[:] = np.eye(3)
        self.local[880:886, 1] += np.linspace(0, 2.1, 6)
        with self.assertRaisesRegex(RuntimeError, "Nonvertical"):
            self.evaluate()

    def test_never_lifted_or_only_briefly_clear(self):
        self.local[880:1200, 2] = COVER
        with self.assertRaisesRegex(RuntimeError, "separation"):
            self.evaluate()
        self.local[960, 2] += 35
        with self.assertRaisesRegex(RuntimeError, "Dragging"):
            self.evaluate()

    def test_notebook_excursion(self):
        poses = self.data["poses"].copy()
        poses[400:451, 1, 0] += np.linspace(0, 0.01001, 51)
        poses[451:502, 1, 0] += np.linspace(0.01001, 0, 51)
        with self.assertRaisesRegex(RuntimeError, "Notebook"):
            verify(**{**self.data, "poses": poses})

    def test_backhand(self):
        links = self.data["links"].copy()
        links[715, self.data["names"].index("right_hand_base_link"), 3:] = Rotation.from_euler(
            "y", -90, degrees=True
        ).as_quat()
        with self.assertRaisesRegex(RuntimeError, "Palm turned up"):
            verify(**{**self.data, "links": links})

    def test_wrong_contact_face_and_missing_force(self):
        rows = list(self.data["contacts"])
        j = next(i for i, c in enumerate(rows) if c[1:3] == BODIES)
        for k, value in [(3, "scan_5"), (10, 1.4), (13, -1)]:
            c = list(self.data["contacts"][j])
            c[k] = value
            rows[j] = tuple(c)
            with self.subTest(field=k), self.assertRaisesRegex(RuntimeError, "sole"):
                verify(**{**self.data, "contacts": rows})
        no_force = [(*r[:6], 0, *r[7:]) if r[1:3] == BODIES else r for r in self.data["contacts"]]
        with self.assertRaisesRegex(RuntimeError, "continuous"):
            verify(**{**self.data, "contacts": no_force})

    def test_rigid_and_elbow_limits(self):
        rows = list(self.data["contacts"])
        rows[0] = (*rows[0][:7], 0.501, *rows[0][8:])
        with self.assertRaisesRegex(RuntimeError, "Rigid penetration"):
            verify(**{**self.data, "contacts": rows})
        links = self.data["links"].copy()
        links[500, self.data["names"].index("Link4_R"), 2] = 1.271
        with self.assertRaisesRegex(RuntimeError, "Elbow height"):
            verify(**{**self.data, "links": links})

    def test_drop_or_unreleased(self):
        missing = [r for r in self.data["contacts"] if r[:2] != (900, "right_middle_DIP_Link")]
        with self.assertRaisesRegex(RuntimeError, "tripod"):
            verify(**{**self.data, "contacts": missing})
        pt = self.data["poses"][-1, 0, :3] + [0, 0, 0.078]
        extra = (
            self.data["steps"],
            "right_thumb_DIP_Link",
            "stamp",
            "pad",
            "scan_5",
            "soft",
            0.2,
            1,
            *pt,
            0,
            1,
            0,
        )
        with self.assertRaisesRegex(RuntimeError, "release"):
            verify(**{**self.data, "contacts": [*self.data["contacts"], extra]})

    def test_unsettled(self):
        poses = self.data["poses"].copy()
        poses[-REST, 0, 0] += 0.00051
        with self.assertRaisesRegex(RuntimeError, "settle"):
            verify(**{**self.data, "poses": poses})


class TestInk(unittest.TestCase):
    def test_no_force_no_ink_and_no_contact_in_air(self):
        sheet = Ink()
        for force in (0.0, MIN_FORCE_N - 1e-6):
            sheet.transfer([45, 0, COVER], np.eye(3), force)
        sheet.transfer([45, 0, COVER + 0.5], np.eye(3), 2)
        sheet.transfer([45, 0, COVER], Rotation.from_euler("x", 4, degrees=True).as_matrix(), 2)
        self.assertFalse(sheet.dirty)
        self.assertFalse(sheet.mask.any())
        sheet.transfer([45, 0, COVER], np.eye(3), MIN_FORCE_N)
        self.assertTrue(sheet.dirty)
        self.assertGreater(np.count_nonzero(sheet.mask), 20000)

    def test_tilt_only_wets_the_low_edge(self):
        sheet = Ink()
        sheet.transfer([0, 0, COVER + 0.5], Rotation.from_euler("y", 1, degrees=True).as_matrix(), 1)
        # +X dips toward the paper, i.e. the left side in the reader's view.
        self.assertTrue(sheet.mask[:, : PAGE_SIZE[0] // 2].any())
        self.assertFalse(sheet.mask[:, PAGE_SIZE[0] // 2 :].any())

    def test_measured_translation_rotation_and_recontact(self):
        sheet = Ink()
        # Neither location is a target. No snapping, time labels or reset on lift.
        sheet.transfer([32, -15, COVER], np.eye(3), 1)
        first = sheet.mask.copy()
        sheet.transfer([32, -15, COVER + 5], np.eye(3), 0)
        np.testing.assert_array_equal(first, sheet.mask)
        sheet.transfer([-32, 15, COVER], Rotation.from_euler("z", 90, degrees=True).as_matrix(), 1)

        def patch(xy):
            x, y = pixels(xy).astype(int)
            r = 28 * PX
            return sheet.mask[y - r : y + r, x - r : x + r]

        left, right = patch([32, -15]), patch([-32, 15])
        self.assertFalse(np.array_equal(left, right))
        np.testing.assert_allclose(np.rot90(left), right, atol=1)
        self.assertTrue(np.all(sheet.mask >= first))
        before = sheet.mask.copy()
        sheet.transfer([-31, 15, COVER], Rotation.from_euler("z", 90, degrees=True).as_matrix(), 1)
        self.assertTrue(np.any(sheet.mask > before))
        self.assertTrue(np.all(sheet.mask >= before))


class TestStampTouch(unittest.TestCase):
    def setUp(self):
        self.labels = {"right": [d + "_tip" for d in DIGITS] + ["palm"] * 446}
        self.result = {"grasp_steps": [101, 481], "lift_steps": [125, 435]}
        self.ticks = 80
        self.samples = []
        for t in range(1, self.ticks + 1):
            row = {
                "tick": t,
                "step": t * SUBSTEPS,
                "sensor_ticks": [t, t],
                "matrix_error": 0.0,
                "surface_error_mm": 0.0,
            }
            for side in ("left", "right"):
                live = side == "right" and 12 <= t <= 61
                peaks = [0.9, 0, 0.16, 0.8, 0] if live else [0.0] * 5
                row[side] = {
                    "targets": ["/World/Objects/stamp"],
                    "depth_mm": peaks,
                    "marker_mm": peaks,
                    "pressure": peaks + [0.0] * 446,
                }
            self.samples.append(row)

    def audit(self):
        return verify_mt(self.samples, self.labels, self.result, self.ticks)

    def test_grasp_includes_both_ends(self):
        result = self.audit()
        self.assertEqual(result["grip_ticks"], [12, 61])
        self.assertEqual(result["min_digits"], 3)
        self.assertEqual(result["lag_ticks"], 0)

    def test_depth_threshold_and_missing_pressure(self):
        for key, value, t in [
            ("depth_mm", 0.15, 12), ("pressure", 0, 41), ("marker_mm", 0, 51), ("depth_mm", 0, 61)
        ]:
            with self.subTest(channel=key, t=t):
                row = self.samples[t - 1]["right"]
                previous = row[key][2]
                row[key][2] = value
                with self.assertRaisesRegex(RuntimeError, "multi-finger"):
                    self.audit()
                row[key][2] = previous

    def test_pressure_and_depth_must_be_on_same_fingers(self):
        self.samples[30]["right"]["pressure"][:5] = [1, 1, 0, 1, 0]
        with self.assertRaisesRegex(RuntimeError, "multi-finger"):
            self.audit()

    def test_stale_sensor_step_or_display(self):
        for key, value in [
            ("tick", 32),
            ("step", 32 * SUBSTEPS),
            ("sensor_ticks", [33, 32]),
            ("matrix_error", 2e-5),
            ("surface_error_mm", 1.0),
        ]:
            with self.subTest(field=key):
                row = self.samples[32]
                previous = row[key]
                row[key] = value
                with self.assertRaisesRegex(RuntimeError, "sync"):
                    self.audit()
                row[key] = previous
        self.samples.pop()
        with self.assertRaisesRegex(RuntimeError, "sync"):
            self.audit()

    def test_wrong_target(self):
        self.samples[31]["right"]["targets"] = ["/World/Objects/notebook"]
        with self.assertRaisesRegex(RuntimeError, "target"):
            self.audit()


class TestStampAssets(unittest.TestCase):
    def test_registration_and_free_scan_layers(self):
        self.assertIs(TASKS[TASK], StampNotebook)
        self.assertEqual(PAIRS[StampNotebook.target], ("stamp", "stamp"))
        stage = Usd.Stage.Open(str(MODELS.parent / "scenes" / f"{TASK}.usda"))
        physics = Usd.Stage.Open(str(MODELS / f"{TASK}_physics.usdc"))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in physics.Traverse()))
        self.assertEqual(
            {p.GetName() for p in physics.GetPrimAtPath("/Objects").GetChildren()}, set(BODIES)
        )
        for camera in ("Overview", "Profile", "Contact", "Detail", "Page", "Sole"):
            self.assertTrue(stage.GetPrimAtPath("/World/" + camera).IsA(UsdGeom.Camera))
        for i, name in enumerate(BODIES):
            path = "/Objects/" + name
            body = physics.GetPrimAtPath(path)
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), MASSES[i])
            scan = stage.GetPrimAtPath("/World" + path + "/scan")
            self.assertTrue(scan.IsA(UsdGeom.Mesh))
            points = np.asarray(scan.GetAttribute("points").Get())
            self.assertEqual(len(points), [15679, 21738][i])
            faces = np.asarray(scan.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
            self.assertEqual(len(faces), [29524, 39138][i])
            uv = UsdGeom.PrimvarsAPI(scan).GetPrimvar("st")
            self.assertEqual(uv.GetInterpolation(), ["vertex", "faceVarying"][i])
            self.assertEqual(len(uv.Get()), [len(points), faces.size][i])
            with Image.open(MODELS.parent / "textures" / f"{TASK}_{name}.png") as image:
                self.assertEqual(image.size, (2048, 2048))
            # No fabricated collision piece. Every triangle belongs to one scan partition.
            triangles = []
            for prim in body.GetChildren():
                self.assertTrue(prim.IsA(UsdGeom.Mesh))
                self.assertEqual(prim.GetAttribute("physics:approximation").Get(), "convexHull")
                self.assertAlmostEqual(
                    prim.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(prim.GetAttribute("physxCollision:restOffset").Get(), 0.0)
                vertices = np.asarray(prim.GetAttribute("points").Get())
                indices = np.asarray(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
                triangles.extend(vertices[indices].reshape(-1, 9).tolist())
            self.assertEqual(sorted(triangles), sorted(points[faces].reshape(-1, 9).tolist()))

    def test_calibrated_face_and_blank_targets(self):
        stage = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
        seal = stage.GetPrimAtPath("/World/Objects/stamp/scan")
        points = np.asarray(seal.GetAttribute("points").Get()) * 1000
        self.assertEqual(points[:, 2].min(), 0)
        base = points[points[:, 2] < 0.5, :2]
        np.testing.assert_allclose(base.min(0) + base.max(0), 0, atol=0.001)
        self.assertLess(np.linalg.norm(base, axis=1).max(), 30.0)
        book = stage.GetPrimAtPath("/World/Objects/notebook/scan")
        vertices = np.asarray(book.GetAttribute("points").Get()) * 1000
        uv = np.asarray(book.GetAttribute("primvars:st").Get())
        faces = np.asarray(book.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
        paper = book.GetChild("paper")
        top = np.array(paper.GetAttribute("indices").Get())
        self.assertEqual(
            str(UsdShade.MaterialBindingAPI(paper).ComputeBoundMaterial()[0].GetPath()),
            "/World/Looks/page",
        )
        triangles = faces[top]
        self.assertTrue((vertices[triangles, 2] > COVER - 0.4).all())
        np.testing.assert_allclose(
            uv.reshape(-1, 3, 2)[top], 0.5 - vertices[triangles, :2] / PAGE_MM, atol=1e-6
        )
        with Image.open(MODELS.parent / "textures" / f"{TASK}_page.png") as image:
            self.assertEqual(image.size, PAGE_SIZE)
            self.assertFalse((np.asarray(image) == INK_RGB).all(2).any())
            for xy in TARGETS:
                self.assertGreater(min(image.getpixel(tuple(pixels(xy)))), 200)
                for offset in ([33.5, 0], [0, -33.5], [0, -42]):
                    self.assertLess(max(image.getpixel(tuple(pixels(xy + offset)))), 100)


if __name__ == "__main__":
    unittest.main()
