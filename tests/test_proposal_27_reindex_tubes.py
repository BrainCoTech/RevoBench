"""Regression tests for free-body geometry and measured tube-swap evidence."""

import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS
from revobench.tabletop.tubes import SwapTubes
from revobench.tabletop.verify_tubes import (
    BODIES,
    DIGITS,
    HOLES,
    MOVES,
    RATE,
    SEAT,
    SETTLE,
    SUBSTEPS,
    TASK,
    expected_links,
    verify,
    verify_mt,
)

MODELS = Path(__file__).resolve().parents[1] / "src" / "revobench" / "models"
GAP = 112
LIFT = 128
CROSS = 160


def fixture(moves=MOVES, height=160, skew=None):
    """Analytic samples in a rotated rack frame, used only to test the verifier."""
    rack = Rotation.from_euler("z", 70, degrees=True)
    palm = Rotation.from_euler("y", 90, degrees=True)
    origin = np.array([0.165, 0.567, 0.8225])
    tubes = np.column_stack((HOLES[:3], np.full(3, SEAT)))
    rows = []

    def add(active=None):
        world = np.vstack((origin, origin + rack.apply(tubes) / 1000))
        poses = np.column_stack((world, np.tile(rack.as_quat(), (4, 1))))
        contacts = [
            ["rack", "desk", "foot_0", "top", "rigid", 6.1, 0, *origin, 0, 0, 1]
        ]
        for j, name in enumerate(BODIES[1:]):
            if tubes[j, 2] == SEAT:
                contacts.append(
                    [
                        name,
                        "rack",
                        "round_0",
                        "foot_0",
                        "rigid",
                        0.28,
                        0,
                        *world[j + 1],
                        0,
                        0,
                        1,
                    ]
                )
            if name == active:
                last = rows[-1]["poses"][j + 1, :3]
                for digit, dx, h in zip(
                    DIGITS[:3], (11, -11, -11), (95, 105, 83), strict=True
                ):
                    point = last + rack.apply([dx, 0, h]) / 1000
                    contacts.append(
                        [
                            f"right_{digit}_DIP_Link",
                            name,
                            "pad",
                            "frost_8",
                            "soft",
                            0.32,
                            1.2,
                            *point,
                            1,
                            0,
                            0,
                        ]
                    )
        rows.append(
            {
                "step": len(rows) + 1,
                "poses": poses,
                "palm": [0, 0, 1, *palm.as_quat()],
                "elbow_m": 1.12,
                "contacts": contacts,
            }
        )

    for name, src, dst in moves:
        for _ in range(GAP):
            add()
        tube = tubes[BODIES.index(name) - 1]
        for direction in ("up", "across", "down"):
            n = CROSS if direction == "across" else LIFT
            for f in np.linspace(0, 1, n):
                if direction == "across":
                    tube[:2] = (1 - f) * HOLES[src] + f * HOLES[dst]
                else:
                    tube[2] = SEAT + (height - SEAT) * (
                        f if direction == "up" else 1 - f
                    )
                    if skew == direction:
                        tube[1] = 5 * np.sin(np.pi * f)
                add(name)
    for _ in range(SETTLE):
        add()
    ticks, rest = divmod(len(rows), SUBSTEPS)
    assert rest == 0
    slide = [0.28, 0.23, 0]
    return {
        "task": TASK,
        "bodies": BODIES,
        "rate_hz": RATE,
        "robot_links": sorted(expected_links()),
        "masses_kg": dict.fromkeys(BODIES, 0.029) | {"rack": 0.54},
        "materials": {
            k: [slide] if k == "rack" else [slide, [0.95, 0.85, 0]] for k in BODIES
        },
        "ticks": ticks,
        "plan_ticks": ticks,
        "samples": rows,
    }


class Exchange(unittest.TestCase):
    def test_swap_in_rack_frame(self):
        result = verify(fixture())
        self.assertEqual(result["final_holes"], {"ruby": 3, "amber": 2, "azure": 1})
        self.assertEqual(
            [(m["from"], m["to"]) for m in result["transfers"]],
            [(1, 4), (3, 1), (4, 3)],
        )
        self.assertAlmostEqual(result["transfers"][1]["high_clearance_mm"], 20)
        self.assertEqual(result["safety"]["robot_links_reporting"], 66)

    def test_extraction_and_insertion(self):
        for direction, reason in [
            ("up", "before complete extraction"),
            ("down", "during insertion"),
        ]:
            with (
                self.subTest(direction=direction),
                self.assertRaisesRegex(RuntimeError, reason),
            ):
                verify(fixture(skew=direction))

    def test_low_transfer(self):
        with self.assertRaisesRegex(RuntimeError, "Low or off-axis"):
            verify(fixture(height=135))

    def test_incomplete_or_wrong_sequence(self):
        with self.assertRaisesRegex(RuntimeError, "three transfers"):
            verify(fixture(moves=MOVES[:2]))
        with self.assertRaisesRegex(RuntimeError, "Wrong tube"):
            verify(fixture(moves=(MOVES[1], MOVES[0], MOVES[2])))

    def test_witness_and_rack(self):
        for slot, offset, reason in [
            (2, 0.0051, "Witness moved"),
            (0, 0.0201, "Rack moved"),
        ]:
            data = fixture()
            data["samples"][200]["poses"][slot, 0] += offset
            with self.subTest(slot=slot), self.assertRaisesRegex(RuntimeError, reason):
                verify(data)

    def test_excess_tilt_and_inverted_palm(self):
        data = fixture()
        row = data["samples"][200]
        row["poses"][1, 3:] = Rotation.from_euler("x", 10.1, degrees=True).as_quat()
        with self.assertRaisesRegex(RuntimeError, "tilt"):
            verify(data)
        row["poses"][1, 3:] = row["poses"][0, 3:]
        row["palm"][3:] = Rotation.from_euler("y", -90, degrees=True).as_quat()
        with self.assertRaisesRegex(RuntimeError, "Palm turned up"):
            verify(data)

    def test_single_substep_grip_loss(self):
        data = fixture()
        row = data["samples"][GAP + LIFT + 40]
        pad = next(c for c in row["contacts"] if c[0] == "right_index_DIP_Link")
        pad[5] = 0.0
        with self.assertRaisesRegex(RuntimeError, "Lost three-finger"):
            verify(data)

    def test_missing_support(self):
        data = fixture()
        data["samples"][-1]["contacts"].pop()
        with self.assertRaisesRegex(RuntimeError, "final base"):
            verify(data)

    def test_rigid_overlap_elbow_and_missing_reports(self):
        data = fixture()
        row = data["samples"][5]
        row["contacts"][0][6] = 0.51
        with self.assertRaisesRegex(RuntimeError, "Rigid penetration"):
            verify(data)
        row["contacts"][0][6] = 0
        row["elbow_m"] = 1.271
        with self.assertRaisesRegex(RuntimeError, "Elbow height"):
            verify(data)
        data["robot_links"].pop()
        with self.assertRaisesRegex(RuntimeError, "Incomplete robot link"):
            verify(data)

    def test_touching_witness_or_using_left_hand(self):
        data = fixture()
        row = data["samples"][GAP + LIFT]
        for link, obj in [
            ("right_index_DIP_Link", "amber"),
            ("left_index_DIP_Link", "ruby"),
        ]:
            row["contacts"].append(
                [link, obj, "pad", "frost_8", "soft", 0.1, 0.3, 0, 0, 1, 0, 0, 1]
            )
            with (
                self.subTest(link=link),
                self.assertRaisesRegex(RuntimeError, "Unexpected contact"),
            ):
                verify(data)
            row["contacts"].pop()

    def test_mt_timing_and_load(self):
        moves = [{"carry_steps": [16, 48]}]
        rows = [
            {
                "tick": t,
                "sensor_step": t * 8,
                "depth_mm": [1, 1, 1, 0, 0],
                "pressure": [0.1] * 5,
            }
            for t in (2, 4, 6)
        ]
        self.assertEqual(verify_mt(6, moves, rows)[0]["frames"], 3)
        for key in ("depth_mm", "pressure"):
            rows[1][key][1] = 0
            with self.assertRaisesRegex(RuntimeError, "three-finger MT"):
                verify_mt(6, moves, rows)
            rows[1][key][1] = 1
        rows[1]["sensor_step"] -= 16
        with self.assertRaisesRegex(RuntimeError, "delayed MT"):
            verify_mt(6, moves, rows)


class TubeAssets(unittest.TestCase):
    def test_viewer_and_joint_profile(self):
        self.assertIs(TASKS[TASK], SwapTubes)
        self.assertEqual(PAIRS[SwapTubes.target], (BODIES[1:],) * 2)
        stage = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
        root = stage.GetDefaultPrim()
        self.assertEqual(len(list(stage.Traverse())), 1)
        q = np.asarray(root.GetAttribute("jointTargetsRad").Get()).reshape(-1, 2, 28)
        self.assertEqual(len(q), sum(root.GetAttribute("ticks").Get()))
        np.testing.assert_allclose(q[0], q[-1], atol=1e-6)
        self.assertLess(np.abs(q[:, 0] - q[0, 0]).max(), 1e-6)
        self.assertLessEqual(np.abs(np.diff(q, axis=0)).max() * RATE / SUBSTEPS, 2)

    def test_physics_and_visible_surfaces(self):
        scene = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
        physics = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
        for key, coeff in [("Grip", (0.95, 0.85, 0)), ("Slide", (0.28, 0.23, 0))]:
            mat = physics.GetPrimAtPath("/" + key)
            for name, v in zip(
                ("staticFriction", "dynamicFriction", "restitution"), coeff, strict=True
            ):
                self.assertAlmostEqual(mat.GetAttribute("physics:" + name).Get(), v)
        for name in BODIES:
            path = "/Objects/" + name
            body = physics.GetPrimAtPath(path)
            visible = scene.GetPrimAtPath("/World" + path)
            self.assertEqual(
                UsdGeom.Xformable(body).GetLocalTransformation(),
                UsdGeom.Xformable(visible).GetLocalTransformation(),
            )
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertEqual(
                body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0
            )
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertAlmostEqual(
                body.GetAttribute("physics:mass").Get(),
                0.54 if name == "rack" else 0.029,
            )
            for part in body.GetChildren():
                self.assertTrue(part.HasAPI(UsdPhysics.CollisionAPI))
                self.assertEqual(
                    part.GetAttribute("physics:approximation").Get(), "convexHull"
                )
                self.assertAlmostEqual(
                    part.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(
                    part.GetAttribute("physxCollision:restOffset").Get(), 0
                )
                xyz = np.asarray(part.GetAttribute("points").Get()) * 1000
                high = name != "rack" and xyz[:, 2].min() >= 64
                self.assertEqual(
                    str(
                        part.GetRelationship("material:binding:physics").GetTargets()[0]
                    ),
                    "/Grip" if high else "/Slide",
                )
                if part.GetName().startswith("deck_"):
                    # Each wedge lies outside all four through bores.
                    for center in HOLES:
                        rel = xyz[:, :2] - center
                        axis = rel.mean(0)
                        self.assertGreater(
                            (rel @ axis).min() / np.linalg.norm(axis), 13.0
                        )

            def vertices(root):
                points = np.vstack(
                    [
                        np.asarray(p.GetAttribute("points").Get())
                        for p in root.GetChildren()
                    ]
                )
                return np.unique(points, axis=0)

            points = vertices(body)
            np.testing.assert_array_equal(points, vertices(visible))
            if name != "rack":
                np.testing.assert_allclose(
                    np.ptp(points, axis=0) * 1000, [22, 22, 128], atol=1e-4
                )
                self.assertLessEqual(
                    np.linalg.norm(points[:, :2], axis=1).max(), 0.011001
                )


if __name__ == "__main__":
    unittest.main()
