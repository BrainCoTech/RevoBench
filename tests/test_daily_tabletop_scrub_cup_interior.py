"""Scrubbing acceptance tests. Pass --trace physics.json to test a recorded run."""

import argparse
import copy
import json
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS
from revobench.tabletop.safety import RIGID_MM, SHOULDER_M, verify_motion
from revobench.tabletop.scrub import (
    CONTACT,
    PROFILE,
    Scrub,
    _profile,
    plan,
)
from revobench.tabletop.verify_scrub import DIGITS, MUG_AXIS_MM, ORIGIN, SUBSTEPS, check

MODELS = Path(__file__).resolve().parents[1] / "src/revobench/models"
NAME = "daily_tabletop_scrub_cup_interior"


def fixture(
    yaw=0,
    radius=38,
    height=63,
    spin=False,
    follow=False,
    drift=0.0,
    brush_deg=375,
    cup_deg=0,
    reverse=False,
):
    """Synthetic substeps for the scorer only. The brush may orbit without yawing."""
    rows = []
    mug = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    for i in range(101):
        r = SimpleNamespace(
            poses=np.empty((SUBSTEPS, 2, 7)),
            contacts=[],
            wall_contacts=[],
            forces={("desk", "mug"): 3.4},
            loads=np.zeros((2, 6)),
            pads={},
        )
        for j in range(SUBSTEPS):
            t = i + (j + 1) / SUBSTEPS
            u = np.clip((t - 12) / 45, 0, 1)
            axis = mug @ MUG_AXIS_MM + [u * drift, 0, 0]
            progress = 1 - abs(2 * u - 1) if reverse else u
            a = np.deg2rad(5 + brush_deg * progress)
            s, c = np.sin(a), np.cos(a)
            brush = mug @ np.diag([1.0, -1.0, -1.0])
            if spin:
                brush = brush @ Rotation.from_euler("z", a).as_matrix()
            z = 90 - (104 - height) * np.clip(min(t - 2, 67 - t) / 9, 0, 1)
            orbit = 0.0 if spin else radius - 18
            p = axis + mug @ [orbit * c, orbit * s, z + 205]
            angle = (brush_deg if follow else cup_deg) * progress
            orientation = mug @ Rotation.from_euler("z", angle, degrees=True).as_matrix()
            center = axis - orientation @ MUG_AXIS_MM
            r.poses[j, 0] = np.r_[
                ORIGIN + center / 1000, Rotation.from_matrix(orientation).as_quat()
            ]
            r.poses[j, 1] = np.r_[ORIGIN + p / 1000, Rotation.from_matrix(brush).as_quat()]
            if 12 <= i < 57 and not spin:
                point = axis + mug @ [radius * c, radius * s, height]
                r.wall_contacts.append((j + 1, 2, 0.1, *point, *(mug @ [-c, -s, 0])))
        r.p = {"mug": center, "brush": p}
        r.r = {"mug": orientation, "brush": brush}
        if r.wall_contacts:
            r.forces["brush", "mug"] = 2.0
        if 1 <= i <= 70:
            for slot, (side, obj) in enumerate((("left", "mug"), ("right", "brush"))):
                r.forces[side, obj] = 0.375
                for finger, digit in enumerate(DIGITS[:3]):
                    label = side + "_" + digit
                    y = -1 if finger == 0 else 1
                    if slot:
                        xyz = p + brush @ [0, 10 * y, 35 + finger * 20]
                    else:
                        xyz = axis + mug @ [0, 41 * y, 40 + finger * 9]
                    r.contacts.append((8, label + "_DIP_Link", obj, "soft", 1, 0.8, *xyz))
                    r.pads[label, obj] = r.loads[slot, finger] = 0.125
        else:
            r.forces["brush", "desk"] = 0.628
        rows.append(r)
    return rows


def counterexamples(rows):
    good = check(rows)
    report = {}
    start = good["scrub_start_tick"] - 1

    def reject(name, fn, message):
        try:
            fn()
        except RuntimeError as e:
            if message not in str(e):
                raise AssertionError(f"{name} failed for a different reason: {e}") from e
            report[name] = str(e)
        else:
            raise AssertionError(f"False pass: {name}")

    for name, options, message in (
        ("fixture_center_spin", {"spin": True}, "Insufficient inner-wall"),
        ("fixture_rim", {"height": 81}, "Insufficient inner-wall"),
        ("fixture_exterior", {"radius": 41}, "Insufficient inner-wall"),
        ("fixture_base", {"height": 42}, "Insufficient inner-wall"),
        ("fixture_rotating_mug", {"follow": True}, "fewer than 3/4"),
        ("cup_only", {"brush_deg": 0, "cup_deg": -375}, "Brush held stationary"),
        ("back_and_forth", {"reverse": True, "brush_deg": 230}, "Insufficient net rotation"),
        ("partial_turn", {"brush_deg": 250}, "Insufficient net rotation"),
        ("fixture_over_20_mm", {"drift": 20.001}, "drift exceeded 20"),
    ):
        reject(name, partial(check, fixture(**options)), message)

    def at(name, alter, message, i=start):
        trial = rows.copy()
        trial[i] = copy.deepcopy(trial[i])
        alter(trial[i])
        reject(name, lambda: check(trial), message)

    def change_force(row, a, b, value):
        row.forces.pop((b, a), None)
        row.forces[a, b] = value

    def walls(name, change, message):
        trial = []
        for r in rows:
            item = copy.copy(r)
            item.forces = r.forces.copy()
            item.wall_contacts = change(r)
            change_force(item, "mug", "brush", sum(c[1] for c in item.wall_contacts) / SUBSTEPS)
            trial.append(item)
        reject(name, lambda: check(trial), message)

    def two_sectors(r):
        result = []
        for c in r.wall_contacts:
            mug = r.poses[c[0] - 1, 0]
            local = Rotation.from_quat(mug[3:]).inv().apply(c[3:6] - (mug[:3] - ORIGIN) * 1000)
            if local[1] >= MUG_AXIS_MM[1]:
                result.append(c)
        return result

    def remove_hand(row, slot):
        side, obj = (("left", "mug"), ("right", "brush"))[slot]
        row.contacts = [c for c in row.contacts if obj not in c[1:3]]
        row.pads = {k: v for k, v in row.pads.items() if k[1] != obj}
        row.loads[slot] = 0
        change_force(row, side, obj, 0.0)

    def append_hit(r, link, name, point):
        r.contacts.append((8, link, name, "soft", 0.0, 0.01, *point))

    def off_head(r, position):
        point = r.p["brush"] + r.r["brush"] @ position
        r.wall_contacts.append((8, 0.0, 0.1, *point, 0, 0, 1))

    def drift(r):
        # The next reported pose is back at the starting point.
        r.poses[2, 0, 0] += 0.021

    def jump(r):
        r.poses[3, 1, 2] += 0.005

    def wrong_display(r):
        r.p["brush"][1] += 0.05

    def invalid(r):
        r.poses[2, 1, 0] = np.nan

    walls("no_wall_contact", lambda r: [], "Insufficient inner-wall")
    walls(
        "zero_impulse",
        lambda r: [(c[0], 0, *c[2:]) for c in r.wall_contacts],
        "Insufficient inner-wall",
    )
    walls(
        "exterior_normals",
        lambda r: [(*c[:6], *(-np.array(c[6:]))) for c in r.wall_contacts],
        "Insufficient inner-wall",
    )
    walls("two_quadrants", two_sectors, "fewer than 3/4")
    # Removing the middle of a nominal revolution still leaves four quadrants
    # but the missing arc must not earn any credit.
    for count in (14, 17):
        trial = fixture()
        for r in trial[23 : 23 + count]:
            r.wall_contacts.clear()
            r.forces["brush", "mug"] = 0.0
        reject(f"unloaded_arc_{count}_ticks", partial(check, trial), "coverage under load")

    walls(
        "weak_load",
        lambda r: [(c[0], 0.001, *c[2:]) for c in r.wall_contacts],
        "Insufficient inner-wall",
    )
    walls(
        "missing_normal",
        lambda r: [(*c[:6], 0, 0, 0) for c in r.wall_contacts],
        "Invalid brush-mug contact",
    )
    walls(
        "wrong_substep",
        lambda r: [(9, *c[1:]) for c in r.wall_contacts],
        "Invalid brush-mug contact",
    )
    walls(
        "excessive_wall_depth",
        lambda r: [(c[0], c[1], RIGID_MM + 0.01, *c[3:]) for c in r.wall_contacts],
        "Invalid brush-mug contact",
    )
    at("missing_wall_report", lambda r: r.wall_contacts.clear(), "Missing brush-mug")
    at("shaft_hits_mug", lambda r: off_head(r, [0, 15, 60]), "Handle touched mug")
    at(
        "wall_point_far_from_head",
        lambda r: off_head(r, [32, 0, 172]),
        "off brush head",
    )
    at("substep_drift", drift, "drift exceeded 20")
    # Introduce the discontinuity before either hand touches an object,
    # so no earlier grip check can mask this trajectory error.
    at("jump", jump, "Discontinuous brush", i=0)
    at("display_disagrees", wrong_display, "Displayed pose")
    at("nonfinite", invalid, "Invalid PhysX")
    at("no_brace", lambda r: remove_hand(r, 0), "Support hand")
    at("no_grip", lambda r: remove_hand(r, 1), "opposed grip")
    at("missing_finger_reports", lambda r: r.contacts.clear(), "Missing pad contact")
    at("no_desk_support", lambda r: change_force(r, "mug", "desk", 0), "Mug left table")
    at(
        "brush_on_table",
        lambda r: change_force(r, "brush", "desk", 1),
        "Brush touched table",
    )
    at(
        "right_touches_mug",
        lambda r: append_hit(r, "right_thumb_DIP_Link", "mug", [0] * 3),
        "Wrong hand",
    )
    at(
        "left_touches_brush",
        lambda r: append_hit(r, "left_index_DIP_Link", "brush", [0] * 3),
        "Wrong hand",
    )
    at(
        "palm_brace",
        lambda r: append_hit(r, "left_palm", "mug", [0] * 3),
        "Wrong hand or link",
    )
    at(
        "touch_bristles",
        lambda r: append_hit(
            r,
            "right_thumb_DIP_Link",
            "brush",
            r.p["brush"] + r.r["brush"] @ [2, -21, 182],
        ),
        "Finger off handle",
    )
    at(
        "inside_brace",
        lambda r: append_hit(
            r,
            "left_index_DIP_Link",
            "mug",
            r.p["mug"] + r.r["mug"] @ (MUG_AXIS_MM + [0, 35, 60]),
        ),
        "Support finger inside cup",
    )
    at(
        "overlap_after_release",
        lambda r: append_hit(
            r,
            "left_index_DIP_Link",
            "mug",
            r.p["mug"] + r.r["mug"] @ (MUG_AXIS_MM + [0, 44, 60]),
        ),
        "Hands not clear",
        -1,
    )
    reject(
        "starts_inside",
        lambda: check(rows[good["mouth_entry_tick"] + 1 :]),
        "enter through mouth",
    )
    reject(
        "no_exit",
        lambda: check(rows[: good["mouth_exit_tick"] - 1]),
        "exit through mouth",
    )
    reject(
        "only_29_clear_ticks",
        lambda: check(rows[: good["last_hand_contact_tick"] + 29]),
        "Hands not clear",
    )
    links = {"Link4_L", "Link4_R", "left_index_DIP_Link", "right_thumb_DIP_Link"}
    for label, a, b, kind, depth, error in (
        ("self_collision", "Link4_L", "Link4_R", "rigid", 0, "self-collision"),
        (
            "pad_collision",
            "left_index_DIP_Link",
            "right_thumb_DIP_Link",
            "soft",
            0,
            "self-collision",
        ),
        ("arm_table", "desk", "Link4_L", "rigid", 0, "hit the table"),
        ("pad_table", "right_thumb_DIP_Link", "desk", "soft", 0, "hit the table"),
        (
            "rigid_overlap",
            "brush",
            "mug",
            "rigid",
            RIGID_MM + 0.001,
            "Rigid penetration",
        ),
        ("unknown_depth", "mug", "desk", "rigid", np.nan, "Invalid contact depth"),
    ):
        reject(label, partial(verify_motion, 1.0, {(a, b, kind): depth}, links), error)
    reject(
        "elbow_high",
        lambda: verify_motion(SHOULDER_M + 0.001, {("mug", "desk", "rigid"): 0}, links),
        "Elbow height",
    )
    return report


def replay(path):
    data = json.loads(path.read_text("utf8"))
    task = Scrub.__new__(Scrub)
    task.frames = []
    for i, row in enumerate(data["frames"], 1):
        if row["tick"] != i:
            raise ValueError("Non-sequential trace")
        for key in ("p", "r"):
            row[key] = {k: np.asarray(v) for k, v in row[key].items()}
        for key in ("pads", "forces"):
            row[key] = {(a, b): v for a, b, v in row[key]}
        for key in ("poses", "loads"):
            row[key] = np.asarray(row[key])
        task.frames.append(SimpleNamespace(**row))
    task.plan = range(len(task.frames))
    task.report_count = data["steps"]
    task.max_elbow = max(r.elbow for r in task.frames)
    task.robot_links = set(data["robot_links"])
    task.pair_depth = {(a, b, k): v for a, b, k, v in data["contacts_mm"]}
    task.masses_kg = data["masses_kg"]
    original = task.verify()
    recorded = data["result"]
    if not isinstance(recorded, dict) or original.keys() != recorded.keys():
        raise AssertionError("Replay did not reproduce the recorded result")
    for name, value in original.items():
        # Linux Kit and Windows NumPy can round atan2 differently. Re-run
        # verification before this comparison, using unchanged pass limits.
        if name.endswith("_deg"):
            np.testing.assert_array_max_ulp(value, recorded[name], maxulp=4)
        elif value != recorded[name]:
            raise AssertionError(f"Replay mismatch for {name}")
    return {"original": original, "rejected": counterexamples(task.frames)}


class ScrubCup(unittest.TestCase):
    def test_registration(self):
        self.assertIs(TASKS[NAME], Scrub)
        self.assertEqual(PAIRS[Scrub.target], ("mug", "brush"))
        self.assertEqual(Scrub.robot, "tabletop_revotron")
        self.assertEqual(len(Scrub.actions), 1)
        self.assertIn("slide_utility_knife", TASKS)

    def test_moving_frame(self):
        base = check(fixture())
        self.assertEqual(base["covered_quadrant_ids"], [0, 1, 2, 3])
        loaded = 1 - 1 / (45 * SUBSTEPS)
        self.assertAlmostEqual(base["relative_wall_turn_deg"], 375 * loaded)
        self.assertAlmostEqual(base["mug_turn_deg"], 0)
        self.assertAlmostEqual(base["relative_tip_turn_deg"], 375 * loaded)
        self.assertAlmostEqual(base["loaded_wall_coverage_deg"], 360)
        self.assertEqual(base["wall_missing_ticks"], 0)
        opposite = check(fixture(brush_deg=-355, cup_deg=15))
        self.assertAlmostEqual(opposite["relative_wall_turn_deg"], -370 * loaded)
        self.assertAlmostEqual(opposite["brush_wall_world_turn_deg"], -355 * loaded)
        self.assertEqual(base["bristle_contact_substeps"], 45 * SUBSTEPS)
        self.assertEqual(base["both_clear_seconds"], 0.5)
        for yaw in (49, 90, -160):
            rotated = check(fixture(yaw))
            self.assertEqual(rotated["quadrant_contact_ticks"], base["quadrant_contact_ticks"])
        self.assertAlmostEqual(check(fixture(drift=20))["mug_drift_scrub_mm"], 20)

    def test_counterexamples(self):
        self.assertGreaterEqual(len(counterexamples(fixture())), 47)

    def test_static_controller_data(self):
        stage = Usd.Stage.Open(str(PROFILE))
        root = stage.GetDefaultPrim()
        self.assertEqual(list(stage.Traverse()), [root])
        self.assertTrue(root.IsA(UsdGeom.Scope))
        self.assertFalse(root.GetAppliedSchemas())
        self.assertFalse(stage.GetRootLayer().subLayerPaths)
        attrs = root.GetAuthoredAttributes()
        self.assertEqual(
            {a.GetName() for a in attrs},
            {
                "jointTargetsRad",
                "bristleLoadN",
                "brushJacobian",
            },
        )
        for attr in attrs:
            self.assertEqual(attr.GetNumTimeSamples(), 0)
            self.assertFalse(attr.GetConnections())
        data = _profile()
        self.assertTrue(all(not array.flags.writeable for array in vars(data).values()))
        self.assertTrue(np.all(data.load[CONTACT[0] + 20 : CONTACT[1] - 20] > 0))
        self.assertTrue(np.all(data.load[: CONTACT[0] - 3] == 0))
        self.assertTrue(np.all(data.load[CONTACT[1] :] == 0))

    def test_pressure_feedback(self):
        def response(measured):
            task = Scrub.__new__(Scrub)
            task.profile = _profile()
            task.previous = measured
            task.load = task.offset = task.integral = 0.0
            t = CONTACT[0] + 25
            offsets = np.array([task._pressure(t) for _ in range(500)])
            self.assertLessEqual(np.max(np.abs(np.diff(offsets))), 0.028 + 1e-12)
            self.assertLessEqual(abs(task.integral), 10)
            return offsets[-1]

        self.assertGreater(response(0), 0)
        self.assertLess(response(2), 0)

    def test_unloaded_interval_earns_no_sweep(self):
        for count in (1, SUBSTEPS):
            rows = fixture(yaw=179, brush_deg=295, cup_deg=-17)
            base = check(rows)
            r = rows[32]
            del r.wall_contacts[:count]
            r.forces["brush", "mug"] = sum(c[1] for c in r.wall_contacts) / SUBSTEPS
            result = check(rows)
            self.assertEqual(result["bristle_missing_substeps"], count)
            self.assertEqual(result["bristle_longest_gap_substeps"], count)
            self.assertAlmostEqual(
                base["loaded_wall_coverage_deg"] - result["loaded_wall_coverage_deg"],
                (count + 1) * 312 / (45 * SUBSTEPS),
            )

    def test_safety_and_runtime_mass(self):
        task = Scrub.__new__(Scrub)
        task.frames = fixture()
        task.plan = range(len(task.frames))
        task.report_count = len(task.frames) * SUBSTEPS
        task.robot_links = {"Link4_R", "Link5_L", "right_thumb_DIP_Link"}
        task.masses_kg = [0.35, 0.064]
        task.max_elbow = SHOULDER_M
        task.pair_depth = {
            ("mug", "desk", "rigid"): RIGID_MM,
            ("right_thumb_DIP_Link", "brush", "soft"): 2.1,
        }
        result = task.verify()["safety"]
        self.assertEqual(result["soft_max_mm"], 2.1)
        self.assertEqual(result["rigid_max_mm"], RIGID_MM)
        for attr, value, message in (
            ("max_elbow", SHOULDER_M + 0.001, "Elbow height"),
            ("pair_depth", {("Link4_R", "desk", "rigid"): 0}, "hit the table"),
            ("pair_depth", {("Link4_R", "Link5_L", "rigid"): 0}, "self-collision"),
            (
                "pair_depth",
                {("brush", "mug", "rigid"): RIGID_MM + 0.001},
                "Rigid penetration",
            ),
            ("pair_depth", {}, "Missing contact evidence"),
            ("masses_kg", [0.35, 0.008], "mass"),
            ("report_count", task.report_count - 1, "Incomplete run"),
        ):
            with self.subTest(attr=attr), self.assertRaisesRegex(RuntimeError, message):
                changed = copy.copy(task)
                setattr(changed, attr, value)
                changed.verify()

    def test_matching_meshes_and_free_bodies(self):
        stage = Usd.Stage.Open(str(MODELS / (NAME + "_physics.usdc")))
        visual = Usd.Stage.Open(str(MODELS / (NAME + ".usdc")))
        bodies = [
            p
            for p in stage.Traverse()
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
            and not p.GetAttribute("physics:kinematicEnabled").Get()
        ]
        self.assertTrue(
            stage.GetPrimAtPath("/Table").GetAttribute("physics:kinematicEnabled").Get()
        )
        self.assertEqual({str(p.GetPath()) for p in bodies}, {"/mug", "/brush"})
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse()))
        self.assertEqual(sum(p.IsA(UsdGeom.Gprim) for p in visual.Traverse()), 2)
        cache = UsdGeom.XformCache()
        for obj, mass in (("mug", 0.35), ("brush", 0.064)):
            body = stage.GetPrimAtPath("/" + obj)
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), mass)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0.0)
            meshes = [p for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI)]
            view_mesh = visual.GetPrimAtPath("/World/Objects/" + obj + "/geometry/mesh")
            for mesh in meshes:
                np.testing.assert_array_equal(
                    np.array(cache.GetLocalToWorldTransform(mesh)),
                    np.array(cache.GetLocalToWorldTransform(view_mesh)),
                )
                self.assertAlmostEqual(
                    mesh.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(mesh.GetAttribute("physxCollision:restOffset").Get(), 0.0)
                mat = stage.GetPrimAtPath(
                    mesh.GetRelationship("material:binding:physics").GetTargets()[0]
                )
                for key, val in (
                    ("staticFriction", 0.95),
                    ("dynamicFriction", 0.85),
                    ("restitution", 0),
                ):
                    self.assertAlmostEqual(mat.GetAttribute("physics:" + key).Get(), val)
            if obj == "mug":
                self.assertEqual(len(meshes), 1)
                self.assertEqual(
                    meshes[0].GetAttribute("physics:approximation").Get(), "convexDecomposition"
                )
                original = Usd.Stage.Open(str(MODELS / "scrub_cup_source/025_mug/textured.usd"))
                scanned = original.GetPrimAtPath("/textured/geometry/mesh")
                for attr in ("points", "faceVertexIndices", "faceVertexCounts"):
                    for p in (view_mesh, meshes[0]):
                        np.testing.assert_array_equal(
                            p.GetAttribute(attr).Get(), scanned.GetAttribute(attr).Get()
                        )
                xyz = np.array(cache.GetLocalToWorldTransform(body))[3, :3]
                np.testing.assert_allclose((xyz - ORIGIN) * 1000, [-140, -60, 0.4], atol=1e-5)
                continue
            points = np.asarray(view_mesh.GetAttribute("points").Get()) * 1000
            ring_z = np.unique(points[:, 2])
            self.assertAlmostEqual(float(np.ptp(ring_z)), 205.0, places=4)
            radii = np.linalg.norm(points[:, :2], axis=1)
            # Extra bore vertices divide the flat sides at the first ring.
            angles = np.arange(16) * np.pi / 8
            normals = np.vstack((np.cos(angles), np.sin(angles)))
            for z in (16, 123):
                ring = points[np.isclose(points[:, 2], z), :2]
                np.testing.assert_allclose((ring @ normals).max(1), 10 * np.cos(np.pi / 16), atol=1e-5)
                corners = np.linalg.norm(np.unique(ring, axis=0), axis=1)
                self.assertEqual(np.isclose(corners, 10).sum(), 16)
            self.assertAlmostEqual(float(radii.max()), 18.0, places=4)
            # Retain the channels between the rows of packed bristles.
            for i, z in enumerate(range(142, 191, 3)):
                row = radii[np.isclose(points[:, 2], z)]
                self.assertGreaterEqual(len(row), 16)
                np.testing.assert_allclose(row, 17.2 if i % 2 else 18, atol=1e-5)
            # The eyelet splits the tail into convex slabs. No individual
            # hull may block the bore, including its through axis along X.
            parts = []
            spans = []
            for mesh in meshes:
                self.assertEqual(mesh.GetAttribute("physics:approximation").Get(), "convexHull")
                p = np.asarray(mesh.GetAttribute("points").Get()) * 1000
                f = np.asarray(mesh.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
                parts.append(p[f])
                cross_section = ConvexHull(p[:, 1:]).equations
                self.assertGreater((cross_section @ [0, 9.5, 1]).max(), 3.5)
                if p[:, 2].max() > 16.01:
                    spans.append(np.unique(p[:, 2]))
                    self.assertEqual(len(p), 32)
            rings = ring_z[ring_z >= 16]
            np.testing.assert_array_equal(spans, np.column_stack((rings[:-1], rings[1:])))
            indices = np.asarray(view_mesh.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
            np.testing.assert_array_equal(np.vstack(parts), points[indices])
            self.assertEqual(len(view_mesh.GetAttribute("primvars:st").Get()), indices.size)
            self.assertAlmostEqual(
                body.GetAttribute("physics:centerOfMass").Get()[2], 0.108, delta=0.005
            )
            inertia = body.GetAttribute("physics:diagonalInertia").Get()
            # Removing mass across X breaks the transverse symmetry.
            self.assertGreater(inertia[0], inertia[1])
            self.assertLess(inertia[0] - inertia[1], 0.001 * inertia[0])
            self.assertGreater(inertia[0], inertia[2])
            self.assertGreater(inertia[2], 0)

    def test_native_joint_plan(self):
        stage = Usd.Stage.Open(str(MODELS / (Scrub.robot + "_physics.usdc")))
        links = [
            p
            for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        self.assertEqual(len(links), 66)
        for link in links:
            self.assertIn("PhysxContactReportAPI", str(link.GetMetadata("apiSchemas")))
            self.assertEqual(link.GetAttribute("physxContactReport:threshold").Get(), 0.0)

        def drives(side):
            names = [f"Joint{i}_{side[0].upper()}" for i in range(1, 8)]
            for digit in DIGITS:
                base = ("CMP", "CMR") if digit == "thumb" else ("MPR",)
                names.extend(
                    f"{side}_{digit}_{link}_joint" for link in (*base, "MCP", "PIP", "DIP")
                )
            attrs = (
                "drive:angular:physics:targetPosition",
                "physics:lowerLimit",
                "physics:upperLimit",
            )
            return [
                [
                    stage.GetPrimAtPath("/revotron_bimanual/joints/" + n).GetAttribute(a).Get()
                    for a in attrs
                ]
                for n in names
            ]

        angles = np.radians(np.array([drives("left"), drives("right")], dtype=float))
        robot = SimpleNamespace(home=angles[:, :, 0], bounds=angles[:, :, 1:])
        seq = plan(robot)
        q = np.stack([v for _, v in seq]).reshape(-1, 2, 28)
        self.assertLess(np.abs(np.diff(q, axis=0)).max() * 60, 2.0)
        motion = q[[label == "Scrub interior" for label, _ in seq]]
        self.assertGreater(np.ptp(motion[:, 1, :7], axis=0).max(), 0.1)
        self.assertLess(np.ptp(motion[:, 1, 4:7], axis=0).max(), 0.85)
        self.assertEqual(np.ptp(motion[:, 0], axis=0).max(), 0)
        # The opposed grip stays fixed at the thumb, index and middle.
        # The last two fingertips curl slightly on the return arc.
        self.assertEqual(np.ptp(motion[:, 1, 7:20], axis=0).max(), 0)
        curl = motion[:, 1, 20:] - motion[0, 1, 20:]
        self.assertTrue(np.all(np.diff(curl, axis=0) >= 0))
        np.testing.assert_allclose(
            curl[-1], [0, 0.00056, 0.00112, 0.00056, 0, 0.00168, 0.00294, 0.00112]
        )
        np.testing.assert_allclose(q[-1], robot.home, atol=1e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    args, remaining = parser.parse_known_args()
    if args.trace:
        print(json.dumps(replay(args.trace), indent=2, allow_nan=False))
    else:
        unittest.main(argv=[__file__, *remaining])
