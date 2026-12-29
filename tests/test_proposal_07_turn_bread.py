"""Geometry, motion and rejection tests for the fork and spatula task.

With --trace, replay real telemetry separately from the analytic test cases.
The unit fixture never controls the simulation or supplies demonstration data.
"""

import argparse
import copy
import gzip
import json
import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS
from revobench.tabletop.bread import TurnBread
from revobench.tabletop.verify_bread import (
    BODIES,
    GRAVITY_STEPS,
    MASSES,
    MODELS,
    RATE,
    SETTLE,
    TASK,
    check_surfaces,
    expected_links,
    geometry,
    measure,
    verify,
    verify_mt,
)

START = SETTLE * 2
END = START + 120


def contact(a, b, point, kind="rigid", load=0.54, depth=0.0):
    return [a, b, kind, load, depth, *point, 0.0, 0.0, 1.0]


def fixture(degrees=180.0, axis="x"):
    """Analytic vectors for the acceptance boundaries. No simulator or renderer."""
    _, normal, center, _, _ = geometry()
    level = Rotation.align_vectors([0, 0, 1], normal)[0]
    facing = Rotation.from_euler("z", 180, degrees=True)
    upright = Rotation.identity()
    rest_z = {
        key: -upright.apply(geometry()[0][key][0])[:, 2].min()
        for key in ("fork", "spatula")
    }
    # +X points down through the palm, +Y points along the spatula shaft.
    palm = Rotation.from_matrix([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).as_quat()
    rows = []
    for k in range(END + SETTLE):
        active = START <= k < END
        theta = degrees * np.clip((k - START + 1) / (END - START), 0, 1)
        turn = Rotation.from_euler(axis, theta, degrees=True)
        pose = turn * level
        c = np.array([0.0, 0.0, 14.0])
        if active:
            c[2] += 65 * np.sin(np.pi * (k - START + 1) / (END - START))
        fork = c + [-205, 0, -2]
        spatula = c + [224, 4, -17]
        resting = k < SETTLE
        if k < START:
            height = 46 * np.sin(np.clip((k - SETTLE) / 80, 0, 1) * np.pi / 2) ** 2
            fork = np.array([-208, 0, height + rest_z["fork"]])
            spatula = np.array([223, 0, height + rest_z["spatula"]])
        tool = upright
        poses = np.array(
            [
                [0, 0, 0, 0, 0, 0, 1],
                [*(c - pose.apply(center)), *pose.as_quat()],
                [*fork, *tool.as_quat()],
                [*spatula, *facing.as_quat()],
            ]
        )
        if active:
            reports = [
                contact("bread", "fork", c + turn.apply([-52, 0, 0]), load=0.20),
                contact("bread", "spatula", c + turn.apply([48, 0, -10]), load=0.34),
            ]
        else:
            reports = [contact("bread", "plate", [0, 0, 4])]
        if resting:
            reports.extend(
                [
                    contact("desk", "fork", fork, load=0.47),
                    contact("desk", "spatula", spatula, load=0.93),
                ]
            )
        if SETTLE <= k < END:
            for obj, hand, origin, x in (
                ("fork", "left", fork, 50),
                ("spatula", "right", spatula, -50),
            ):
                for digit, y in (("thumb", -8), ("index", 8), ("middle", 9)):
                    point = origin + tool.apply([x, y, 9])
                    reports.append(
                        contact(
                            f"{hand}_{digit}_DIP_Link", obj, point, "soft", 1.0, 2.0
                        )
                    )
        rows.append(
            {
                "step": k + 1,
                "poses": poses,
                "hand_xyzw": np.stack([palm, palm]),
                "elbow_m": 1.1,
                "contacts": reports,
            }
        )
    ticks = len(rows) // 8
    return {
        "task": TASK,
        "rate_hz": RATE,
        "steps": len(rows),
        "ticks": ticks,
        "plan_ticks": ticks,
        "frames": [{} for _ in range(ticks)],
        "robot_links": sorted(expected_links()),
        "hand_frames": ["left_hand_base_link", "right_hand_base_link"],
        "masses_kg": MASSES.copy(),
        "material_properties": {
            name: ([[0.30, 0.25, 0]] if name in ("fork", "spatula") else [])
            + [[0.95, 0.85, 0]]
            for name in BODIES
        },
        "body_order": BODIES,
        "samples": rows,
    }


def reject(op, message):
    try:
        op()
    except RuntimeError as exc:
        if message not in str(exc):
            raise AssertionError(f"Unexpected rejection, expected {message}") from exc
        return str(exc)
    raise AssertionError(f"False success, expected {message}")


def counterexamples():
    clean = fixture()
    errors = {}
    mid = START + 45

    def trial(name, message, mutate, k=mid):
        data = clean.copy()
        rows = data["samples"] = clean["samples"].copy()
        rows[k] = copy.deepcopy(rows[k])
        mutate(rows[k])
        errors[name] = reject(lambda data=data: verify(data), message)

    def change(name, message, **changes):
        errors[name] = reject(lambda: verify({**clean, **changes}), message)

    def entry(name, message, i, j, value, k=mid):
        trial(name, message, lambda row: row["contacts"][i].__setitem__(j, value), k)

    def extra(name, message, a, b, k=mid):
        trial(
            name,
            message,
            lambda row: row["contacts"].append(contact(a, b, [0, 0, 0])),
            k,
        )

    change("wrong_clock", "Wrong trace", rate_hz=60)
    change(
        "missing_hardware", "Incomplete robot", robot_links=clean["robot_links"][:-1]
    )
    change(
        "substituted_link",
        "Incomplete robot",
        robot_links=["other", *clean["robot_links"][1:]],
    )
    change("reduced_mass", "Runtime mass", masses_kg={**MASSES, "spatula": 0.012})
    change(
        "changed_friction",
        "Unexpected material",
        material_properties={
            **clean["material_properties"],
            "fork": [[1.2, 0.85, 0.0]],
        },
    )
    change("truncated", "Incomplete run", samples=clean["samples"][:-1])
    change(
        "swapped_hands",
        "Missing or invalid hand",
        hand_frames=clean["hand_frames"][::-1],
    )
    trial("missing_hand", "Missing or invalid hand", lambda row: row.pop("hand_xyzw"))
    for j, tool in enumerate(("fork", "spatula")):
        current = Rotation.from_quat(clean["samples"][START - 4]["poses"][j + 2, 3:])
        vertical = (current * Rotation.from_euler("y", 80, degrees=True)).as_quat()
        trial(
            f"{tool}_vertical",
            "Vertical tool",
            lambda row, j=j, vertical=vertical: row["poses"].__setitem__(
                (j + 2, slice(3, 7)), vertical
            ),
            START - 4,
        )
        if tool == "spatula":
            steep = (current * Rotation.from_euler("y", 51, degrees=True)).as_quat()
            trial(
                "steep_blade",
                "Spatula pitch",
                lambda row, steep=steep: row["poses"].__setitem__(
                    (3, slice(3, 7)), steep
                ),
                START - 4,
            )
        for axis, reason in (("y", "Palm up"), ("x", "Thumb web")):
            rot = Rotation.from_quat(clean["samples"][mid]["hand_xyzw"][j])
            bad = (rot * Rotation.from_euler(axis, 180, degrees=True)).as_quat()
            trial(
                f"{tool}_reversed_{axis}",
                reason,
                lambda row, j=j, bad=bad: row["hand_xyzw"].__setitem__(j, bad),
            )
    trial("dropped_substep", "Incomplete run", lambda row: row.update(step=0))
    trial("elbow", "Elbow height", lambda row: row.update(elbow_m=1.271))
    trial(
        "one_substep_flight",
        "Unsupported",
        lambda row: row["contacts"].__delitem__(slice(0, 2)),
    )
    trial("early_loss", "No initial plate", lambda row: row["contacts"].clear(), 98)
    trial("startup_gap", "No initial plate", lambda row: row["contacts"].clear(), 0)
    trial(
        "invalid_rotation", "Invalid rotation", lambda row: row["poses"][1, 3:].fill(0)
    )
    trial(
        "off_plate_rim",
        "past plate rim",
        lambda row: row["poses"].__setitem__((1, 0), 85),
        -1,
    )
    trial(
        "late_bounce",
        "Unstable landing position",
        lambda row: row["poses"].__setitem__((1, 2), 32),
        -9,
    )
    trial(
        "impaled_fork",
        "fork intersects",
        lambda row: row["poses"].__setitem__((2, slice(0, 3)), [-115, 0, 17]),
        -32,
    )
    entry("rigid_over_limit", "Rigid penetration", 1, 4, 0.5001)
    entry("nan_contact", "Invalid contact", 1, 3, float("nan"))
    entry("adhesive_force", "tensile", 0, 3, -0.6)
    entry("unsupported_normal", "No initial plate", 0, 10, -1, 90)
    entry("thumb_lost", "opposing handle grip", 2, 3, 0)
    entry("wrong_hand", "Wrong hand", 2, 0, "right_thumb_DIP_Link")
    entry("grasp_at_head", "outside handle", 2, 5, 1200)
    extra("hand_touches_slice", "Robot touched bread", "left_index_DIP_Link", "bread")
    extra("palm_touches_slice", "Robot touched bread", "bread", "right_hand_base_link")
    extra("moves_plate", "Robot pushed plate", "plate", "left_index_DIP_Link")
    extra("bread_on_table", "non-support", "bread", "desk")
    extra("arm_table", "hit the table", "desk", "Link5_R")
    extra("self", "self-collision", "Link5_L", "Link7_R")
    extra("drag_after_lift", "returned to desk", "desk", "spatula", START - 3)
    entry("loss_in_transit", "grip during transfer", 1, 3, 0, START - 4)
    for tool in ("spatula", "fork"):
        data = copy.deepcopy(clean)
        for row in data["samples"][SETTLE:START]:
            row["contacts"].append(contact("desk", tool, [0, 0, 0], load=0.18))
        errors[f"{tool}_still_loaded"] = reject(
            lambda data=data: verify(data), "No sustained dual pickup"
        )
        data = copy.deepcopy(clean)
        # Raise the handle and leave the leading edge on the desk. The
        # lowest vertex must expose the drag even with no load report.
        j = BODIES.index(tool)
        rotation = Rotation.from_euler("y", 13, degrees=True) * (
            Rotation.identity()
            if tool == "fork"
            else Rotation.from_euler("z", 180, degrees=True)
        )
        height = -rotation.apply(geometry()[0][tool][0])[:, 2].min()
        for row in data["samples"][SETTLE:START]:
            row["poses"][j, 3:] = rotation.as_quat()
            row["poses"][j, 2] = height
            row["poses"][j, 0] = 240 if tool == "spatula" else -240
            for hit in row["contacts"]:
                if hit[1] == tool:
                    x = -50 if tool == "spatula" else 50
                    hit[5:8] = row["poses"][j, :3] + rotation.apply([x, 0, 9])
        errors[f"{tool}_edge_drag"] = reject(
            lambda data=data: verify(data), "No sustained dual pickup"
        )
    for j, tool in enumerate(("fork", "spatula"), 2):
        data = copy.deepcopy(clean)
        for row in data["samples"][SETTLE:START]:
            row["poses"][j, 3:] = [1, 0, 0, 0]
        errors[f"{tool}_upside_down"] = reject(
            lambda data=data: verify(data), "No sustained dual pickup"
        )
        data = copy.deepcopy(clean)
        for row in data["samples"][:SETTLE]:
            row["contacts"] = [
                hit
                for hit in row["contacts"]
                if not (hit[0] == "desk" and hit[1] == tool)
            ]
        errors[f"{tool}_floating_start"] = reject(
            lambda data=data: verify(data), "Missing initial desk"
        )
        data = copy.deepcopy(clean)
        data["samples"][15]["poses"][j, 3:] = [1, 0, 0, 0]
        errors[f"{tool}_wrong_face_at_start"] = reject(
            lambda data=data: verify(data), "Inverted"
        )
    for name, deg, axis in (
        ("under_turn", 164.99, "y"),
        ("yaw_only", 180, "z"),
        ("over_turn", 195.01, "y"),
    ):
        errors[name] = reject(
            lambda deg=deg, axis=axis: verify(fixture(deg, axis)), "did not turn"
        )
    for name, message, indices in (
        ("no_fork", "Missing fork edge", (0,)),
        ("no_spatula", "No spatula under", (1,)),
        ("no_left_pad", "fingertip pad", (2, 3, 4)),
        ("two_left_pads", "Fewer than three", (4,)),
        ("two_right_pads", "Fewer than three", (7,)),
    ):
        data = copy.deepcopy(clean)
        for row in data["samples"][START:END]:
            for i in indices:
                if i < 2:
                    row["contacts"][i][3] = 0
                else:
                    row["contacts"][i][2:5] = ["rigid", 1.0, 0.05]
        errors[name] = reject(lambda data=data: verify(data), message)
    data = copy.deepcopy(clean)
    for i, row in enumerate(data["samples"][START:END]):
        row["contacts"][i % 2][3] = 0
    errors["alternating_only"] = reject(
        lambda data=data: verify(data), "Missing coordinated"
    )
    return errors


class BreadChecks(unittest.TestCase):
    def test_orientation_boundaries_and_hold(self):
        for angle in (165, 180, 195):
            with self.subTest(angle=angle):
                result = verify(fixture(angle))
                self.assertAlmostEqual(
                    result["normal_turn_deg"], min(angle, 360 - angle), places=5
                )
                self.assertEqual(result["hold_seconds"], 0.5)
                self.assertEqual(result["both_tools_substeps"], 120)
                self.assertGreaterEqual(result["dual_pickup_s"], 0.25)
                self.assertGreater(result["peak_shared_clearance_mm"], 40)
                self.assertEqual(result["safety"]["soft_max_mm"], 2)

    def test_late_transfer_to_plate(self):
        data = fixture()
        for row in data["samples"][START + 88 : START + 92]:
            row["contacts"][:2] = [contact("bread", "plate", [0, 0, 4])]
        metrics = verify(data)
        self.assertEqual(metrics["plate_alone_during_turn_substeps"], 4)

    def test_face_up_pickup(self):
        data = fixture()
        result = verify(data)
        for tool in ("fork", "spatula"):
            self.assertGreater(
                result["tool_orientation"][tool]["initial_working_normal_z"], 0.8
            )
            self.assertLess(
                result["hand_posture"][tool]["maximum_palm_z_in_contact"], 0
            )
            self.assertGreater(
                result["hand_posture"][tool]["minimum_web_to_head_cosine"], 0
            )

    def test_gravity_phase_audit(self):
        data = fixture()
        prefix = copy.deepcopy(data["samples"][:GRAVITY_STEPS])
        prefix[0]["contacts"].clear()
        data["samples"] = prefix + data["samples"]
        for k, row in enumerate(data["samples"], 1):
            row["step"] = k
        data["frames"] = [
            {"label": "Gravity"} for _ in range(GRAVITY_STEPS // 8)
        ] + data["frames"]
        data["steps"] = len(data["samples"])
        data["gravity_steps"] = GRAVITY_STEPS
        data["ticks"] = data["plan_ticks"] = len(data["frames"])
        self.assertEqual(verify(data)["settling_unloaded_steps"], 1)
        prefix[-1]["contacts"].clear()
        with self.assertRaisesRegex(RuntimeError, "Unsettled plate"):
            verify(data)
        prefix[0]["contacts"].append(contact("desk", "Link4_L", [0, 0, 0]))
        with self.assertRaisesRegex(RuntimeError, "hit the table"):
            verify(data)

    def test_counterexamples(self):
        errors = counterexamples()
        self.assertGreaterEqual(len(errors), 30)

    def test_overlapping_spatula_triangles(self):
        row = fixture()["samples"][0]
        pos, r, *_ = measure([row["poses"]])
        pos[0, 3] = [95, 0, 9]
        with self.assertRaisesRegex(RuntimeError, "spatula intersects"):
            check_surfaces(pos, r)

    def test_tine_clearance(self):
        pos = np.zeros((1, 4, 3))
        rot = np.tile(np.eye(3), (1, 4, 1, 1))
        pos[0, 3] = [300, 0, 0]
        # Flat end of the four tines is at x=150. The crust starts at x=-50.
        pos[0, 2] = [-199.93, 0, 5]
        check_surfaces(pos, rot)
        pos[0, 2, 0] = -199.49
        with self.assertRaisesRegex(RuntimeError, "tine tips"):
            check_surfaces(pos, rot)

    def test_mt(self):
        frame = {
            side: {"depth_mm": [2, 1, 1, 0, 0], "pressure": [0.5, 0.2, 0.3, 0, 0]}
            for side in ("left", "right")
        }
        rows = [[0, frame], [2, copy.deepcopy(frame)]]
        self.assertEqual(verify_mt(rows, 4, 8, 24), {"left": 3, "right": 3})
        with self.assertRaisesRegex(RuntimeError, "Missing MT sample"):
            verify_mt(rows[1:], 4, 8, 24)
        for side in frame:
            bad = copy.deepcopy(rows)
            bad[1][1][side]["pressure"] = [0.5, 0.2, 0, 0.3, 0]
            with self.assertRaisesRegex(RuntimeError, "MT fingers on " + side):
                verify_mt(bad, 4, 8, 24)

    def test_motion(self):
        stage = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
        root = stage.GetDefaultPrim()
        self.assertEqual(list(stage.Traverse()), [root])
        self.assertEqual(
            [a.GetName() for a in root.GetAuthoredProperties()], ["jointTargetsRad"]
        )
        q = np.asarray(root.GetAttribute("jointTargetsRad").Get()).reshape(-1, 2, 28)
        self.assertTrue(np.isfinite(q).all())
        self.assertLessEqual(np.abs(np.diff(q, axis=0)).max() * 60, 2)
        self.assertTrue((q[: GRAVITY_STEPS // 8] == q[0]).all())

    def test_assets(self):
        scene = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
        physics = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
        self.assertIs(TASKS[TASK], TurnBread)
        self.assertEqual(PAIRS[TurnBread.target], ("fork", "spatula"))
        for key in BODIES:
            root = "/Objects/" + key
            body = physics.GetPrimAtPath(root)
            visible = scene.GetPrimAtPath("/World" + root)
            self.assertEqual(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(visible).GetLocalTransformation(),
            )
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), MASSES[key])
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)

            def triangles(mesh):
                return np.asarray(mesh.GetAttribute("points").Get())[
                    np.asarray(mesh.GetAttribute("faceVertexIndices").Get()).reshape(
                        -1, 3
                    )
                ]

            parts = []
            for col in body.GetChildren():
                self.assertTrue(col.HasAPI(UsdPhysics.CollisionAPI))
                self.assertEqual(
                    col.GetAttribute("physics:approximation").Get(), "convexHull"
                )
                self.assertAlmostEqual(
                    col.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(col.GetAttribute("physxCollision:restOffset").Get(), 0)
                self.assertEqual(
                    str(
                        col.GetRelationship("material:binding:physics").GetTargets()[0]
                    ),
                    "/Steel"
                    if key in ("fork", "spatula") and len(parts) >= 4
                    else "/Kitchen",
                )
                parts.append(triangles(col))
            mesh = visible.GetChild("mesh")
            surface = triangles(mesh)
            np.testing.assert_array_equal(np.vstack(parts), surface)
            uv = np.asarray(mesh.GetAttribute("primvars:st").Get())
            self.assertEqual(uv.shape, (3 * len(surface), 2))
            self.assertTrue(((0 <= uv) & (uv <= 1)).all())
            normals = np.asarray(mesh.GetAttribute("normals").Get())
            self.assertEqual(normals.shape, (3 * len(surface), 3))
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
            if key == "bread":
                # The exposed top of the loaf rises above both shoulders.
                x, y, z = surface.reshape(-1, 3).T * 1000
                self.assertGreater(y[abs(x) < 10].max(), y[abs(x) > 40].max() + 6)
                np.testing.assert_allclose([z.min(), z.max()], [-10, 10])
            if key != "plate":
                api = UsdPhysics.MassAPI(body)
                moments = np.sort(api.GetDiagonalInertiaAttr().Get())
                self.assertGreater(moments[0], 0)
                self.assertLess(moments[2], moments[0] + moments[1])
                self.assertAlmostEqual(api.GetPrincipalAxesAttr().Get().GetLength(), 1)
                center = np.asarray(api.GetCenterOfMassAttr().Get())
                if key == "bread":
                    self.assertLess(np.linalg.norm(center), 0.001)
                else:
                    # A steel head shifts the balance toward the blade.
                    self.assertGreater(center[0], 0)
                    self.assertLess(center[0], 0.066)
        steel = physics.GetPrimAtPath("/Steel")
        for name, value in zip(
            ("staticFriction", "dynamicFriction", "restitution"), (0.30, 0.25, 0)
        ):
            self.assertAlmostEqual(steel.GetAttribute("physics:" + name).Get(), value)
        mat = physics.GetPrimAtPath("/Kitchen")
        for name, value in zip(
            ("staticFriction", "dynamicFriction", "restitution"), (0.95, 0.85, 0)
        ):
            self.assertAlmostEqual(mat.GetAttribute("physics:" + name).Get(), value)


def replay(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as stream:
        data = json.load(stream)
    report = {"analytic_fixture_rejections": counterexamples(), "source": path.name}
    try:
        report["native_result"] = verify(data)
    except RuntimeError as error:
        report["native_failure"] = str(error)
    report["native_passed"] = "native_result" in report
    # A failing trace may already trip a different check before the injected fault.
    if not report["native_passed"]:
        return report
    # Inject faults in copies of a passing trace and check the specific rejection.
    rejection = {}
    for name, a, b, depth, reason in (
        ("self", "Link4_L", "Link4_R", 0.01, "self-collision"),
        ("table", "right_index_DIP_Link", "desk", 0.02, "hit the table"),
        ("depth", "fork", "desk", 0.501, "Rigid penetration"),
        ("hand", "bread", "left_thumb_DIP_Link", 0.01, "Robot touched bread"),
    ):
        rows = data["samples"].copy()
        index = len(rows) // 2
        bad = contact(a, b, [0, 0, 0], depth=depth)
        rows[index] = {**rows[index], "contacts": [*rows[index]["contacts"], bad]}
        rejection[name] = reject(
            lambda rows=rows: verify({**data, "samples": rows}), reason
        )
    report["injected_faults_on_copies_of_trace"] = rejection
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    args, remaining = parser.parse_known_args()
    if args.trace:
        print(json.dumps(replay(args.trace), indent=2, allow_nan=False))
    else:
        unittest.main(argv=[__file__, *remaining])
