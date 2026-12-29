"""Utility knife asset and acceptance tests. Run with unittest without starting Kit.

Run this file with --trace <physics.json> to replay the same counterexamples
on measured traces. The default fixture exercises exactly 80%, 10% and 0.5 s.
"""

import argparse
import copy
import json
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from revobench.tabletop import PAIRS, TASKS
from revobench.tabletop.knife import SHAPES, Knife, plan
from revobench.tabletop.safety import RIGID_MM, SHOULDER_M, verify_motion
from revobench.tabletop.verify_knife import check

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "src/revobench/models"
NAME = "slide_utility_knife"


def set_slide(r, q):
    r.joints["travel"] = q
    r.p["slider"] = r.p["knife"] + r.r["knife"] @ np.array([7.48098, 56.73759 + q, 6.69669])


def boundary_rows():
    # Pure oracle fixture. No poses or joint states are written to a simulator.
    rows = []
    for i, value in enumerate([0, 8, 32, 64, 32, 8] + [8] * 30):
        r = SimpleNamespace(
            p={"knife": np.zeros(3)},
            r={"knife": np.eye(3), "slider": np.eye(3)},
            joints={},
            thumb_y=value,
            thumb_in_palm=np.array([0.0, value, 0.0]),
            palm_in_case=np.zeros(3),
            contacts=[],
            pads={},
            forces={("desk", "housing"): 1.4},
        )
        set_slide(r, value)
        if 1 <= i <= 5:
            r.forces.update(
                {
                    ("right", "slider"): 0.6,
                    ("right", "button"): 0.6,
                    ("left", "housing"): 1.0,
                    ("right", "housing"): 1.0,
                }
            )
            r.pads["right_thumb", "button"] = 0.6
            for hand_digit in ("right_index", "right_middle", "left_thumb", "left_index"):
                r.pads[hand_digit, "housing"] = 0.5
                r.contacts.append(
                    (1, hand_digit + "_DIP_Link", "housing", "soft", 4.0, 0.5, 0, 0, 0)
                )
            r.contacts.append((1, "right_thumb_DIP_Link", "button", "soft", 4.8, 0.9, 0, 0, 0))
        rows.append(r)
    return rows


def read_trace(path):
    source = json.loads(path.read_text("utf8"))
    rows = []
    for x in source["frames"]:
        for k in ("p", "r"):
            x[k] = {a: np.asarray(v) for a, v in x[k].items()}
        for k in ("pads", "forces"):
            x[k] = {(a, b): v for a, b, v in x[k]}
        rows.append(SimpleNamespace(**x))
    return rows, source


def counterexamples(rows):
    good = check(rows)
    report = {}
    peak = good["peak_tick"] - 1
    release = good["last_slider_contact_tick"]

    def reject(name, fn, expected):
        try:
            fn()
        except RuntimeError as e:
            if expected not in str(e):
                raise AssertionError(f"Unexpected failure of {name}: {e}") from e
            report[name] = str(e)
        else:
            raise AssertionError(f"False pass: {name}")

    def at(name, alter, expected, tick=peak):
        trial = rows.copy()
        trial[tick] = copy.deepcopy(rows[tick])
        alter(trial[tick])
        reject(name, lambda: check(trial), expected)

    def no_thumb(r):
        r.pads.pop(("right_thumb", "button"))
        r.forces["right", "button"] = 0.0
        r.forces["right", "slider"] = 0.0
        r.contacts = [c for c in r.contacts if "button" not in c[1:3]]

    def contact(body, part, material):
        return lambda r: r.contacts.append((4, body, part, material, 0.1, 0.1, 0, 0, 0))

    at("index_instead_of_thumb", contact("right_index_DIP_Link", "button", "soft"), "holding thumb")
    at("thumb_hard_shell", contact("right_thumb_DIP_Link", "button", "rigid"), "holding thumb")
    at("support_touches_button", contact("left_thumb_DIP_Link", "button", "soft"), "holding thumb")
    at("support_body_contact", lambda r: r.forces.update({("slider", "left"): 0.1}), "Support hand")
    at("blade_contact", contact("right_index_DIP_Link", "blade", "soft"), "blade or spring")
    at("spring_contact", contact("left_index_DIP_Link", "spring", "soft"), "blade or spring")
    at("arm_pins_housing", contact("Link5_L", "housing", "rigid"), "Only fingers")
    at("lost_button_on_push", no_thumb, "Thumb pad lost", good["stroke_start_tick"])
    at("passive_return", no_thumb, "Thumb pad lost", good["stroke_end_tick"] - 1)
    at("body_force_without_thumb_pad", lambda r: r.pads.pop(("right_thumb", "button")), "thumb pad")
    for digit in ("right_index", "right_middle", "left_index", "left_thumb"):
        at(
            "lost_" + digit,
            lambda r, key=digit: r.pads.pop((key, "housing")),
            "Driving hand" if digit.startswith("right") else "Support hand",
        )
    at("thumb_without_contact_reports", lambda r: r.contacts.clear(), "substep contact")
    at(
        "no_right_handle_load",
        lambda r: r.forces.update({("right", "housing"): 0.0}),
        "Handle load",
    )
    at("no_left_handle_load", lambda r: r.forces.update({("left", "housing"): 0.0}), "Handle load")
    at(
        "handle_retouched_in_hold",
        contact("left_index_DIP_Link", "housing", "rigid"),
        "Hands not clear",
        -1,
    )
    at(
        "thumb_still_overlapping",
        contact("right_thumb_DIP_Link", "button", "soft"),
        "Driving hand let go",
        -1,
    )
    at(
        "lost_desk_support",
        lambda r: [r.forces.pop(k, None) for k in (("desk", "housing"), ("housing", "desk"))],
        "work surface",
    )
    at("fake_limit", lambda r: r.joints.update(travel=62.0), "measured blade")
    at("off_rail", lambda r: r.p["slider"].__setitem__(0, r.p["slider"][0] + 1.0), "measured blade")
    at("invalid_sample", lambda r: r.joints.update(travel=np.nan), "Invalid travel")
    at("open_start", lambda r: set_slide(r, 10.0), "start closed", 0)
    at("not_retracted", lambda r: set_slide(r, 8.01), "return to 10%", -1)
    at("rebound_then_closes", lambda r: set_slide(r, 9.0), "Thumb pad lost", release + 2)
    short = rows[: release + 29]
    reject("only_29_release_ticks", lambda: check(short), "release shorter")
    shallow = [SimpleNamespace(**{**vars(r), "joints": {}, "p": r.p.copy()}) for r in rows]
    for r, original in zip(shallow, rows):
        set_slide(r, min(63.99, original.joints["travel"]))
    reject("stops_short_of_80_percent", lambda: check(shallow), "Less than 80%")
    for label, field, value, msg in (
        ("stationary_thumb", "thumb_y", 5.0, "active thumb"),
        ("wrist_only", "thumb_in_palm", np.zeros(3), "independent thumb"),
    ):
        changed = [SimpleNamespace(**{**vars(r), field: value}) for r in rows]
        reject(label, partial(check, changed), msg)
    links = {"Link4_R", "Link5_L", "right_thumb_DIP_Link", "left_index_DIP_Link"}
    for name, a, b, kind, value, error in (
        ("arm_self_collision", "Link5_L", "Link4_R", "rigid", 0.01, "self-collision"),
        (
            "hand_self_collision",
            "left_index_DIP_Link",
            "right_thumb_DIP_Link",
            "soft",
            0.01,
            "self-collision",
        ),
        ("wrist_hits_table", "desk", "Link4_R", "rigid", 0.01, "hit the table"),
        ("pad_hits_table", "right_thumb_DIP_Link", "desk", "soft", 0.01, "hit the table"),
        ("rigid_overlap", "housing", "desk", "rigid", RIGID_MM + 0.001, "Rigid penetration"),
        ("missing_depth", "housing", "desk", "rigid", np.nan, "Invalid contact depth"),
    ):
        reject(name, partial(verify_motion, 1.0, {(a, b, kind): value}, links), error)
    reject(
        "elbow_above_shoulder",
        lambda: verify_motion(SHOULDER_M + 0.001, {("housing", "desk", "rigid"): 0.1}, links),
        "Elbow height",
    )
    return report


def replay(path):
    rows, data = read_trace(path)
    # Replay the exact public entry point, including the common safety checks.
    finished = Knife.__new__(Knife)
    finished.frames = rows
    finished.plan = range(len(rows))
    finished.report_count = data["steps"]
    finished.travel = 80.0
    finished.robot_links = set(data["robot_links"])
    finished.max_elbow = max(r.elbow for r in rows)
    finished.pair_depth = {(a, b, k): v for a, b, k, v in data["contacts_mm"]}
    finished.masses_kg = data["masses_kg"]
    metrics = finished.verify()
    return {"original": metrics, "rejected": counterexamples(rows)}


class UtilityKnife(unittest.TestCase):
    def test_registered_skill(self):
        self.assertIs(TASKS[NAME], Knife)
        self.assertEqual(PAIRS[Knife.target], ("knife", ("knife", "slider")))
        self.assertEqual(len(Knife.actions), 1)

    def test_thresholds_and_counterexamples(self):
        rows = boundary_rows()
        metrics = check(rows)
        self.assertEqual(metrics["extended_pct"], 80.0)
        self.assertEqual(metrics["retracted_pct"], 10.0)
        self.assertEqual(metrics["released_seconds"], 0.5)
        self.assertGreaterEqual(len(counterexamples(rows)), 37)

    def test_release_starts_at_separation(self):
        rows = boundary_rows()
        after = rows[6]
        # One more control frame of unloaded overlap. The handle and all
        # supporting pads remain loaded, as in a real release.
        after.pads = {k: v for k, v in rows[5].pads.items() if k[1] == "housing"}
        after.forces.update({("right", "housing"): 1.0, ("left", "housing"): 1.0})
        after.contacts = [c for c in rows[5].contacts if c[2] == "housing"]
        after.contacts.append((8, "right_thumb_DIP_Link", "button", "soft", 0.0, 0.02, 0, 0, 0))
        with self.assertRaisesRegex(RuntimeError, "release shorter"):
            check(rows)
        rows.append(copy.deepcopy(rows[-1]))
        passed = check(rows)
        self.assertEqual(passed["last_slider_contact_tick"], 7)
        self.assertEqual(passed["last_slider_force_tick"], 6)
        self.assertEqual(passed["released_seconds"], 0.5)
        for finger, msg in (
            ("right_index", "Driving hand let go"),
            ("left_thumb", "Support hand left"),
        ):
            lost = copy.deepcopy(rows)
            lost[6].pads.pop((finger, "housing"))
            with self.assertRaisesRegex(RuntimeError, msg):
                check(lost)

    def test_verify_applies_all_safety_limits(self):
        t = Knife.__new__(Knife)
        t.frames = boundary_rows()
        t.plan = range(len(t.frames))
        t.report_count = 8 * len(t.frames)
        t.travel = 80.0
        t.robot_links = {"Link4_R", "Link5_L", "right_thumb_DIP_Link"}
        t.max_elbow = SHOULDER_M
        t.pair_depth = {
            ("housing", "desk", "rigid"): RIGID_MM,
            ("right_thumb_DIP_Link", "button", "soft"): 2.2,
        }
        t.masses_kg = [0.12439, 0.01561]
        result = t.verify()["safety"]
        self.assertEqual(result["soft_max_mm"], 2.2)
        self.assertEqual(result["rigid_max_mm"], RIGID_MM)
        for attr, value, msg in (
            ("max_elbow", 1.5, "Elbow height"),
            ("pair_depth", {("Link4_R", "desk", "rigid"): 0.0}, "hit the table"),
            ("pair_depth", {("Link4_R", "Link5_L", "rigid"): 0.0}, "self-collision"),
            ("pair_depth", {("housing", "desk", "rigid"): RIGID_MM + 1.0e-4}, "Rigid penetration"),
            ("pair_depth", {}, "Missing contact evidence"),
            ("masses_kg", [1.07658, 0.01561], "mass"),
            ("report_count", t.report_count - 1, "Incomplete run"),
        ):
            with self.subTest(attr=attr, case=msg), self.assertRaisesRegex(RuntimeError, msg):
                changed = copy.copy(t)
                setattr(changed, attr, value)
                changed.verify()

    def test_all_robot_bodies_report_without_dynamics_overrides(self):
        stage = Usd.Stage.Open(str(MODELS / (Knife.robot + "_physics.usdc")))
        self.assertEqual(stage.GetRootLayer().subLayerPaths, ["./revotron_physics.usdc"])
        links = [
            p
            for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        self.assertEqual(len(links), 66)
        for p in links:
            self.assertIn("PhysxContactReportAPI", str(p.GetMetadata("apiSchemas")))
            self.assertEqual(p.GetAttribute("physxContactReport:threshold").Get(), 0.0)
            spec = stage.GetRootLayer().GetPrimAtPath(p.GetPath())
            self.assertEqual(set(spec.attributes.keys()), {"physxContactReport:threshold"})

    def test_exact_geometry_mass_and_rail(self):
        stage = Usd.Stage.Open(str(MODELS / (NAME + "_physics.usdc")))
        visual = Usd.Stage.Open(str(MODELS / (NAME + ".usdc")))
        source = Usd.Stage.Open(str(MODELS / "utility_source/model_utility_knife_3.usd"))
        tool = stage.GetPrimAtPath("/tool")
        objects = list(Usd.PrimRange(tool))
        bodies = [p for p in objects if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.assertEqual({p.GetName() for p in bodies}, {"E_body_1", "E_link_blade_2"})
        self.assertEqual(
            {p.GetName() for p in stage.GetPseudoRoot().GetChildren()}, {"Table", "tool"}
        )
        for p in bodies:
            self.assertFalse(p.GetAttribute("physics:kinematicEnabled").Get())
            self.assertTrue(p.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(p.GetAttribute("physxRigidBody:disableGravity").Get())
        self.assertAlmostEqual(
            stage.GetPrimAtPath("/tool/E_body_1").GetAttribute("physics:mass").Get(), 0.12439
        )
        slider = UsdPhysics.MassAPI(stage.GetPrimAtPath("/tool/E_link_blade_2"))
        self.assertAlmostEqual(slider.GetMassAttr().Get(), 0.015610622)
        moments = np.asarray(slider.GetDiagonalInertiaAttr().Get())
        self.assertTrue(np.all(moments > 0) and 2 * moments.max() < moments.sum())
        self.assertTrue(slider.GetCenterOfMassAttr().HasAuthoredValueOpinion())
        self.assertAlmostEqual(slider.GetPrincipalAxesAttr().Get().GetLength(), 1.0)
        joints = [p for p in objects if p.IsA(UsdPhysics.Joint)]
        self.assertEqual(len(joints), 1)
        rail = UsdPhysics.PrismaticJoint(joints[0])
        self.assertEqual(str(rail.GetAxisAttr().Get()), "Y")
        self.assertEqual(rail.GetLowerLimitAttr().Get(), 0.0)
        self.assertAlmostEqual(rail.GetUpperLimitAttr().Get(), 0.08)

        def original(p):
            return source.GetPrimAtPath(str(p.GetPath()).replace("/tool/", "/root/"))

        for a in joints[0].GetAuthoredAttributes():
            self.assertEqual(a.Get(), original(joints[0]).GetAttribute(a.GetName()).Get())
        colliders = [p for p in objects if p.HasAPI(UsdPhysics.CollisionAPI)]
        self.assertEqual(len(colliders), 4)
        self.assertEqual({p.GetName() for p in colliders}, set(SHAPES))
        meshes = [p for p in visual.Traverse() if p.IsA(UsdGeom.Gprim)]
        self.assertEqual(len(meshes), 4)
        by_name = {p.GetName(): p for p in meshes}
        cache = UsdGeom.XformCache()

        def vertices(p):
            m = np.array(cache.GetLocalToWorldTransform(p))
            return np.asarray(p.GetAttribute("points").Get()) @ m[:3, :3] + m[3, :3]

        for p in colliders:
            v = by_name[SHAPES[p.GetName()]]
            self.assertEqual(
                p.GetAttribute("physics:approximation").Get(),
                original(p).GetAttribute("physics:approximation").Get(),
            )
            for attr in ("points", "faceVertexIndices", "faceVertexCounts"):
                np.testing.assert_array_equal(
                    p.GetAttribute(attr).Get(), original(p).GetAttribute(attr).Get()
                )
                np.testing.assert_array_equal(
                    p.GetAttribute(attr).Get(), v.GetAttribute(attr).Get()
                )
            np.testing.assert_allclose(vertices(p), vertices(v), atol=1e-8, rtol=0)
            mat = p.GetRelationship("material:binding:physics").GetTargets()[0]
            src = original(p).GetRelationship("material:binding:physics").GetTargets()[0]
            for key in ("density", "staticFriction", "dynamicFriction", "restitution"):
                self.assertEqual(
                    stage.GetPrimAtPath(mat).GetAttribute("physics:" + key).Get(),
                    source.GetPrimAtPath(src).GetAttribute("physics:" + key).Get(),
                )

    def test_thumb_motion_in_joint_space(self):
        # Read the same joint order from the pinned Public robot without loading Kit.
        stage = Usd.Stage.Open(str(MODELS / "revotron_physics.usdc"))

        def drives(side):
            names = [f"Joint{i}_{side[0].upper()}" for i in range(1, 8)]
            for digit in ("thumb", "index", "middle", "ring", "little"):
                base = ("CMP", "CMR") if digit == "thumb" else ("MPR",)
                names.extend(
                    f"{side}_{digit}_{link}_joint" for link in (*base, "MCP", "PIP", "DIP")
                )
            return [
                [
                    stage.GetPrimAtPath("/revotron_bimanual/joints/" + n).GetAttribute(a).Get()
                    for a in (
                        "drive:angular:physics:targetPosition",
                        "physics:lowerLimit",
                        "physics:upperLimit",
                    )
                ]
                for n in names
            ]

        angles = np.radians(np.array([drives("left"), drives("right")], dtype=float))
        robot = SimpleNamespace(home=angles[:, :, 0], bounds=angles[:, :, 1:])
        seq = plan(robot)
        q = np.stack([v for _, v in seq]).reshape(-1, 2, 28)
        self.assertTrue(np.isfinite(q).all())
        self.assertLess(np.abs(np.diff(q, axis=0)).max() * 60, 2.0)
        for name in ("Extend", "Retract"):
            hand = q[[label == name for label, _ in seq], 1]
            self.assertGreater(np.ptp(hand[:, 7]), 0.6)
            self.assertGreater(np.ptp(hand[:, 9]), 0.5)
            self.assertTrue(np.all(np.ptp(hand[:, 12:20], axis=0)[[1, 5]] > 0.005))
            np.testing.assert_allclose(np.ptp(hand[:, :7], axis=0), 0.0, atol=1e-8)
        np.testing.assert_allclose(q[-1], robot.home, atol=1e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    args, remaining = parser.parse_known_args()
    if args.trace:
        print(json.dumps(replay(args.trace), indent=2, allow_nan=False))
    else:
        unittest.main(argv=[__file__, *remaining])
