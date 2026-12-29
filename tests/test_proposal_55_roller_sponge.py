"""Analytic two-stroke reference, failures at individual steps, and native USD structure."""

import hashlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import trimesh
from pxr import Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, RollerSponge
from revobench.tabletop.roller_sponge import SpongeSkin
from revobench.tabletop.verify_roller_sponge import (
    BARREL,
    BODIES,
    CENTERS,
    DAMPING,
    DIGITS,
    FOAM,
    GAP,
    GRIP,
    HALF_BARREL,
    HANDLE,
    HEIGHT,
    HZ,
    MASSES,
    MODELS,
    ORIGIN,
    PARK,
    PITCH,
    RADIUS,
    SCOUR,
    SIDES,
    SKIN,
    SPAN,
    STIFFNESS,
    STRIPS,
    STROKE,
    SUBSTEPS,
    TASK,
    WIDTH,
    crown_error,
    reporting_names,
    rest_skin,
    strip_profile,
    verify,
    verify_mt,
)


def fixture(*, distance=92, back=92, rotation=1, lift=True, compression=5.5):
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
        [0, 0, 44, 44, HEIGHT - compression, HEIGHT - compression, 44, 44, 0],
    )
    if not lift:
        z[1020:] = RADIUS + (HEIGHT - compression) * (
            1 - np.clip((positions[1020:] - 1020) / 260, 0, 1)
        )
    poses = np.zeros((n, len(BODIES), 7))
    poses[:, 0, :3] = ORIGIN + np.column_stack((np.zeros(n), y, z)) / 1000
    poses[:, 0, 3:] = Rotation.from_euler(
        "x", -rotation * (distance * out - back * returning) / RADIUS
    ).as_quat()
    poses[:, 1, :3] = ORIGIN + [0, 0, HEIGHT / 2000]
    poses[:, 1:, 6] = 1
    poses[:, 2:, :3] = poses[:, 1:2, :3]
    poses[:, 2:, 1] += CENTERS / 1000
    # Tangencies of the circular barrel with the flat and bordering strips.
    reach = (PITCH - GAP) / 2
    contact_y = np.clip(y[:, None], CENTERS - reach, CENTERS + reach)
    radial = np.sqrt(np.maximum(0, RADIUS**2 - (contact_y - y[:, None]) ** 2))
    depth = np.maximum(0, radial - RADIUS + compression)
    poses[400:1021, 2:, 2] -= depth[400:1021] / 1000
    velocities = np.zeros((n, len(BODIES), 6))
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
            for j in np.flatnonzero(depth[i]):
                force = STIFFNESS * depth[i, j] / 1000
                point = ORIGIN + np.array([0, contact_y[i, j], HEIGHT - depth[i, j]]) / 1000
                contacts.append(
                    (i + 1, STRIPS[j], "pin", "rigid", force, 0.02, "barrel", *point)
                )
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
        "q": np.zeros((n, 2, 28)),
        "names": names,
        "contacts": contacts,
        "masses": MASSES,
        "materials": [[BARREL, GRIP, GRIP], [FOAM] * (7 + 3 * len(STRIPS))],
        "phases": phases,
        "steps": n,
        "plan_ticks": n // SUBSTEPS,
    }


class TestRolling(unittest.TestCase):
    def test_both_strokes(self):
        metrics = verify(**fixture())
        for key in ("forward", "return"):
            self.assertAlmostEqual(metrics[key]["distance_mm"], 92)
            self.assertGreaterEqual(metrics[key]["coverage"], 0.8)
            self.assertAlmostEqual(metrics[key]["rolling_ratio"], 1)
        self.assertLess(metrics["forward"]["angle_rad"], 0)
        self.assertGreater(metrics["return"]["angle_rad"], 0)
        self.assertAlmostEqual(metrics["compression"]["max_mm"], 5.5)
        self.assertEqual(metrics["compression"]["residual_mm"], 0)
        self.assertEqual(metrics["min_fingers"], [3, 3])
        self.assertEqual(metrics["safety"]["robot_links_reporting"], 66)
        self.assertLess(metrics["skin"]["max_crown_error_mm"], 0.00001)
        self.assertEqual(metrics["skin"]["crown_samples"], 1600 * len(STRIPS))

    def test_velocity_spike_on_one_substep(self):
        for side, joint, limit in [(0, 3, 150), (1, 0, 150), (0, 4, 240), (1, 27, 240)]:
            f = fixture()
            f["q"][555, side, joint] = np.radians(limit + 0.1) / HZ
            with (
                self.subTest(side=side, joint=joint),
                self.assertRaisesRegex(RuntimeError, "joint velocity"),
            ):
                verify(**f)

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
        f["contacts"] = [c for c in f["contacts"] if not (c[0] == 700 and c[1] in STRIPS)]
        with self.assertRaisesRegex(RuntimeError, "Interrupted barrel"):
            verify(**f)

    def test_overlap_without_force_cannot_count_as_contact(self):
        f = fixture()
        for i, c in enumerate(f["contacts"]):
            if c[0] == 700 and c[1] in STRIPS:
                f["contacts"][i] = (*c[:4], 0, *c[5:])
        with self.assertRaisesRegex(RuntimeError, "Interrupted barrel"):
            verify(**f)

    def test_coverage_uses_loaded_contact_points(self):
        f = fixture()
        # The centre travelled far enough, but a load concentrated on the
        # inside of the starting patch did not cover 80% of the sponge.
        contacts = f["contacts"]
        i = max(
            (i for i, c in enumerate(contacts) if c[0] == 401 and c[1] in STRIPS),
            key=lambda i: contacts[i][-2],
        )
        c = contacts[i]
        contacts[i] = (*c[:4], 5, *c[5:])
        with self.assertRaisesRegex(RuntimeError, "80% contact coverage"):
            verify(**f)

    def test_compression_requires_moving_strips(self):
        with self.assertRaisesRegex(RuntimeError, "4-8 mm"):
            verify(**fixture(compression=3.99))
        f = fixture()
        f["poses"][:, 2:, 2] = f["poses"][:, 1:2, 2]
        with self.assertRaisesRegex(RuntimeError, "4-8 mm"):
            verify(**f)

    def test_displaced_or_jammed_strip(self):
        for tick, axis, delta, reason in [
            (600, 1, 0.0001, "vertical travel"),
            (600, 2, -0.008, "vertical travel"),
            (600, 2, -0.001, "Non-local"),
            (1240, 2, -0.00051, "elastic rebound"),
            (1530, 2, -0.0001, "not settled"),
        ]:
            f = fixture()
            f["poses"][tick, 2, axis] += delta
            with (
                self.subTest(tick=tick, reason=reason),
                self.assertRaisesRegex(RuntimeError, reason),
            ):
                verify(**f)

    def test_sponge_contact_on_backing_or_wrong_strip(self):
        for name, reason in [("sponge", "Unexpected pin"), (STRIPS[-1], "sponge top")]:
            f = fixture()
            i = next(i for i, c in enumerate(f["contacts"]) if c[0] == 490 and c[1] in STRIPS)
            step, _, *rest = f["contacts"][i]
            f["contacts"][i] = (step, name, *rest)
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, reason):
                verify(**f)

    def test_end_cap_and_non_cylindrical_contact(self):
        for section, x, reason in (
            ("left", 0, "Wrong rolling"),
            ("barrel", 0.06, "cylindrical"),
        ):
            f = fixture()
            f["contacts"].append(
                (490, "pin", STRIPS[0], "rigid", 0.5, 0.01, section, x, 0.45, 0.841)
            )
            with self.subTest(section=section), self.assertRaisesRegex(RuntimeError, reason):
                verify(**f)

    def test_penetration_self_contact_and_table(self):
        for a, b, depth, reason in [
            ("pin", STRIPS[0], 0.501, "Rigid penetration"),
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
                    "marker_mm": [signal] * 5,
                    "pressure": [signal] * 5 + [0.0] * 446,
                }
            self.samples.append(row)

    def check(self):
        return verify_mt(self.samples, self.regions, {"work_steps": [9, 72]}, 10)

    def test_simultaneous_depth_and_pressure(self):
        result = self.check()
        self.assertEqual(result["work_ticks"], 8)
        for side in SIDES:
            self.assertEqual(result[side]["min_fingers"], 5)

    def test_missing_or_mismatched_finger(self):
        for side in SIDES:
            for key in ("depth_mm", "marker_mm", "pressure"):
                values = self.samples[4][side][key]
                values[2] = 0.0
                with (
                    self.subTest(side=side, key=key),
                    self.assertRaisesRegex(RuntimeError, "five-finger MT"),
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


class TestSkin(unittest.TestCase):
    def setUp(self):
        self.stage = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
        self.prim = self.stage.GetPrimAtPath(SKIN)
        self.skin = SpongeSkin(self.prim)

    def test_welded_shell_and_rest_envelope(self):
        self.assertLess(rest_skin()[0], 0.00001)
        meshes = [p for p in self.stage.Traverse() if p.IsA(UsdGeom.Mesh)]
        self.assertEqual({str(p.GetPath()) for p in meshes}, {SKIN, "/World/Objects/pin/scan"})
        mesh = UsdGeom.Mesh(self.prim)
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 4)
        shell = trimesh.Trimesh(self.skin.rest, faces, process=False)
        self.assertTrue(shell.is_volume)
        self.assertEqual(shell.euler_number, 2)
        self.assertEqual(mesh.GetNormalsInterpolation(), "vertex")
        self.assertGreaterEqual(len(np.unique(self.skin.rest[:, 1])), 90)
        self.assertGreaterEqual(self.skin.rows.shape[1], 32)
        pad = self.prim.GetChild("backing")
        z = self.skin.rest[faces, 2] * 1000 + HEIGHT / 2
        np.testing.assert_array_equal(
            pad.GetAttribute("indices").Get(), np.flatnonzero(z.mean(axis=1) < SCOUR)
        )
        self.assertTrue(np.all((z.min(1) >= SCOUR - 1e-5) | (z.max(1) <= SCOUR + 1e-5)))
        uv = np.asarray(self.prim.GetAttribute("primvars:st").Get())
        normal_uv = np.asarray(self.prim.GetAttribute("primvars:st1").Get())
        np.testing.assert_allclose(normal_uv, uv + [0.5, 0], atol=1e-7)
        self.assertEqual(len(uv), faces.size)
        self.assertTrue(((uv > 0) & (uv < [0.5, 1])).all())
        # Each material unwraps continuously from its cap across all four walls.
        for mask in (z.mean(1) < SCOUR, z.mean(1) > SCOUR):
            ids = faces[mask].ravel()
            coords = uv.reshape(-1, 4, 2)[mask].reshape(-1, 2)
            order = np.argsort(ids)
            same = np.diff(ids[order]) == 0
            self.assertFalse(np.diff(coords[order], axis=0)[same].any())

    def test_profile_is_pinned_and_c1_without_overshoot(self):
        travel = np.random.default_rng(57).uniform(0, STROKE, len(STRIPS))
        curve = strip_profile(travel)
        np.testing.assert_allclose(curve(CENTERS), travel, atol=1e-12)
        np.testing.assert_allclose(
            curve(CENTERS - 1e-8, 1), curve(CENTERS + 1e-8, 1), atol=1e-7
        )
        for y, a, b in zip(CENTERS[:-1], travel[:-1], travel[1:], strict=True):
            values = curve(np.linspace(y, y + PITCH, 30))
            self.assertGreaterEqual(values.min(), min(a, b) - 1e-12)
            self.assertLessEqual(values.max(), max(a, b) + 1e-12)

    def test_show_uses_only_measured_strips_and_edits_layer(self):
        def matrices(poses):
            m = np.tile(np.eye(4), (len(poses), 1, 1))
            m[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
            m[:, :3, 3] = poses[:, :3]
            return m

        edits = Sdf.Layer.CreateAnonymous()
        self.stage.GetSessionLayer().subLayerPaths = [edits.identifier]
        task = RollerSponge.__new__(RollerSponge)
        task.robot = SimpleNamespace(stage=self.stage, edits=edits)
        task.objs = [self.stage.GetPrimAtPath("/World/Objects/" + name) for name in BODIES]
        task.skin = self.skin
        rotation = Rotation.from_euler("xyz", [0.3, -0.2, 0.9])
        poses = np.zeros((len(BODIES), 7))
        poses[:, 3:] = rotation.as_quat()
        poses[1, :3] = [0.01, 0.48, 0.83]
        local = np.zeros((len(STRIPS), 3))
        local[:, 1] = CENTERS
        rest = self.skin.rest
        fraction = np.clip((rest[:, 2] * 1000 + HEIGHT / 2 - SCOUR) / (HEIGHT - SCOUR), 0, 1)
        with patch.dict(sys.modules, {"revobench.physics": SimpleNamespace(matrices=matrices)}):
            for j in range(len(STRIPS)):
                travel = np.zeros(len(STRIPS))
                travel[j] = STROKE
                local[:, 2] = -travel
                poses[2:, :3] = poses[1, :3] + rotation.apply(local / 1000)
                task.poses = poses.copy()
                task.show()
                np.testing.assert_array_equal(task.poses, poses)
                p = np.asarray(self.skin.points.Get())
                n = np.asarray(self.skin.normals.Get())
                np.testing.assert_array_equal(p[:, :2], rest[:, :2])
                np.testing.assert_array_equal(p[fraction == 0], rest[fraction == 0])
                np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=2e-7)
                self.assertGreater(np.max(abs(n - self.skin.normal)), 0.4)
                delta = (rest[:, 2] - p[:, 2]) * 1000
                expected = fraction * strip_profile(travel)(rest[:, 1] * 1000)
                np.testing.assert_allclose(delta, expected, atol=2e-6)
                self.assertLess(crown_error(p[self.skin.rows, 2], travel[:, None]), 1e-5)
            task.poses[0, :3] = [1, -2, 3]
            task.show()
            np.testing.assert_array_equal(self.skin.points.Get(), p)
        self.assertFalse(self.stage.GetRootLayer().dirty)
        self.assertTrue(edits.dirty)
        edits.Clear()
        np.testing.assert_array_equal(self.skin.points.Get(), rest)
        np.testing.assert_array_equal(self.skin.normals.Get(), self.skin.normal)

    def test_reject_one_wrong_crown(self):
        heights = self.skin.rest[self.skin.rows, 2].copy()
        heights[3, 12] -= 0.000151
        with self.assertRaisesRegex(RuntimeError, "PhysX crowns"):
            crown_error(heights, np.zeros((len(STRIPS), 1)))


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

    def test_scan_atlases_and_turning_profile(self):
        expected = {
            "pin": "df7a34763a74351eeac0345adbb6705d139c9412999dbf5c3bccafd28bb22677",
            "sponge": "635ffb4398e0ed2896e16683e12ff58313a4d2a7c602873409f9e0ec38dbee5f",
        }
        for name, digest in expected.items():
            atlas = self.display.GetPrimAtPath("/World/Looks/" + name + "/Atlas")
            file = atlas.GetAttribute("inputs:file").Get()
            self.assertEqual(file.path, f"../textures/{TASK}_{name}.png")
            self.assertEqual(
                hashlib.sha256((MODELS / file.path).read_bytes()).hexdigest(), digest
            )
        pin = self.display.GetPrimAtPath("/World/Objects/pin/scan")
        points = np.array(pin.GetAttribute("points").Get()) * 1000
        self.assertEqual(len(points), 19136)
        self.assertEqual(len(pin.GetAttribute("primvars:st").Get()), len(points))
        self.assertEqual(len(pin.GetAttribute("faceVertexCounts").Get()), 35604)
        x = abs(points[:, 0])
        radial = np.linalg.norm(points[:, 1:], axis=1)
        np.testing.assert_allclose(radial[x < HALF_BARREL], RADIUS, atol=1e-4)
        np.testing.assert_allclose(radial[(x > 68) & (x < 143)], HANDLE, atol=1e-4)
        self.assertAlmostEqual(np.ptp(points[:, 0]), 320, delta=0.1)

    def test_full_stroke_clears_neighbors_and_scouring_layer(self):
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])

        def boxes(name):
            body = self.physics.GetPrimAtPath("/Objects/" + name)
            for part in body.GetChildren():
                box = cache.ComputeWorldBound(part).ComputeAlignedRange()
                yield (
                    (np.asarray(box.GetMin()) - ORIGIN) * 1000,
                    (np.asarray(box.GetMax()) - ORIGIN) * 1000,
                )

        pad = list(boxes("sponge"))
        previous = None
        for name in STRIPS:
            pieces = list(boxes(name))
            lo = np.min([a for a, _ in pieces], axis=0)
            hi = np.max([b for _, b in pieces], axis=0)
            np.testing.assert_allclose([lo[0], hi[0]], [-WIDTH / 2, WIDTH / 2], atol=1e-5)
            if previous is not None:
                self.assertAlmostEqual(lo[1] - previous, GAP, places=5)
            previous = hi[1]
            for bottom, top in pieces:
                for lower, upper in pad:
                    overlap = np.minimum(top, upper) - np.maximum(bottom, lower)
                    if (overlap[:2] > 0).all():
                        self.assertGreater(bottom[2] - STROKE, upper[2])

    def test_free_pin_and_floating_pad_with_only_passive_springs(self):
        self.assertEqual(
            hashlib.sha256((MODELS / (TASK + "_physics.usdc")).read_bytes()).hexdigest(),
            "0aaea016d61d21d577ccd4fe5d64c46e4f34a025f1b0fc5a3191ce85746b9ae7",
        )
        stage = self.physics
        objects = stage.GetPrimAtPath("/Objects")
        roots = {p.GetName() for p in stage.GetPseudoRoot().GetChildren()}
        self.assertEqual(roots, {"Objects", "Table", "Foam", "Wood", "Wax", "Springs"})
        self.assertEqual({p.GetName() for p in objects.GetChildren()}, set(BODIES))
        self.assertEqual(
            {p.GetName() for p in objects.GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)},
            set(BODIES),
        )
        self.assertTrue(objects.GetChild("sponge").HasAPI(UsdPhysics.ArticulationRootAPI))
        joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
        self.assertEqual(len(joints), len(STRIPS))
        for name, center in zip(STRIPS, CENTERS, strict=True):
            prim = stage.GetPrimAtPath("/Springs/" + name)
            self.assertTrue(prim.IsA(UsdPhysics.PrismaticJoint))
            joint = UsdPhysics.PrismaticJoint(prim)
            self.assertEqual(
                list(map(str, joint.GetBody0Rel().GetTargets())), ["/Objects/sponge"]
            )
            self.assertEqual(
                list(map(str, joint.GetBody1Rel().GetTargets())), ["/Objects/" + name]
            )
            self.assertEqual(joint.GetAxisAttr().Get(), "Z")
            np.testing.assert_allclose(joint.GetLocalPos0Attr().Get(), [0, center / 1000, 0])
            self.assertAlmostEqual(joint.GetLowerLimitAttr().Get(), -STROKE / 1000)
            self.assertEqual(joint.GetUpperLimitAttr().Get(), 0)
            drive = UsdPhysics.DriveAPI(prim, "linear")
            self.assertEqual(drive.GetTypeAttr().Get(), "force")
            self.assertEqual(drive.GetTargetPositionAttr().Get(), 0)
            self.assertEqual(drive.GetTargetVelocityAttr().Get(), 0)
            self.assertAlmostEqual(drive.GetStiffnessAttr().Get(), STIFFNESS)
            self.assertAlmostEqual(drive.GetDampingAttr().Get(), DAMPING)
        self.assertAlmostEqual(sum(MASSES[1:]), 0.065)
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
            if name == "pin":
                parts = {"barrel": BARREL, "left": GRIP, "right": GRIP}
            elif name == "sponge":
                parts = dict.fromkeys(("cloth", "left", "right", "left_rim", "right_rim"), FOAM)
            else:
                self.assertFalse(list(view.GetChildren()))
                parts = dict.fromkeys(("crown", "left", "right"), FOAM)
                if name in (STRIPS[0], STRIPS[-1]):
                    parts["end"] = FOAM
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
                    if part == "crown":
                        points = np.array(shape.GetAttribute("points").Get()) * 1000
                        self.assertEqual(
                            shape.GetAttribute("physics:approximation").Get(), "convexHull"
                        )
                        np.testing.assert_allclose(
                            np.ptp(points, axis=0), [WIDTH, PITCH - GAP, 1.5], atol=1e-5
                        )
                        self.assertAlmostEqual(points[:, 2].max(), HEIGHT / 2, places=5)
                        self.assertEqual(len(points), 12)
                    else:
                        self.assertTrue(shape.IsA(UsdGeom.Cube))
                        size = np.array(shape.GetAttribute("xformOp:scale").Get()) * 1000
                        if part == "cloth":
                            np.testing.assert_allclose(size[:2], [WIDTH, SPAN])
