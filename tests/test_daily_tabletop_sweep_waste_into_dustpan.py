"""Offline sweep acceptance and adversarial replay. No Kit imports required."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pxr import Usd, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS
from revobench.tabletop.safety import verify_motion
from revobench.tabletop.sweep import HOME, Sweep, plan
from revobench.tabletop.verify_sweep import (
    BODIES,
    FINGERS,
    ORIGIN,
    PAPERS,
    check,
    verify_heights,
    verify_mt,
)

NAME = "daily_tabletop_sweep_waste_into_dustpan"
ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
LINKS = {f"{s}_{f}_DIP_Link" for s in ("left", "right") for f in FINGERS} | {
    f"link{i}" for i in range(56)
}


def fixture():
    """One second of floor support following withdrawal, only for testing the oracle."""
    rows = []
    rot = Rotation.from_euler("y", 90, degrees=True)
    for tick in range(75):
        x = max(-30, 30 - 5 * tick)
        brush = x + 11 if tick < 15 else 30
        r = SimpleNamespace(
            poses=np.zeros((8, 5, 7)),
            palms=np.zeros((8, 2, 7)),
            right_grip=np.zeros((8, 4, 3)),
            contacts=[],
        )
        r.poses[:, :, 6] = 1
        r.poses[:, :, :3] = (
            ORIGIN
            + np.array([[0, 0, 0], [brush, 0, 0], *[[x, y, 10] for y in [-30, 0, 30]]]) * 0.001
        )
        r.palms[:, :, 3:] = rot.as_quat()
        r.palms[:, :, :3] = (
            ORIGIN
            + np.array([[-182, 0, 32], [brush + 120, 0, 32]]) * 0.001
            - rot.apply([0.09, 0, 0.12])
        )
        r.right_grip[:, :, 0] = [0, 0.07, 0.02, 0.07]
        for s in range(1, 9):

            def add(a, b, ca, cb, normal=(0, 0, 1), kind="rigid", y=0, r=r, s=s, brush=brush):
                x, z = brush, 10
                if kind == "soft":
                    x = brush + 120 if b == "brush" else -182
                    y = -10 if "thumb" in a else 10
                    z = 32
                r.contacts.append([s, a, b, kind, 0.2, 0, x, y, z, *normal, ca, cb])

            add("dustpan", "desk", "lip", "table")
            if tick < 9:
                add("brush", "desk", "bristles", "table")
            else:
                add("brush", "dustpan", "bristles", "floor")
            for i, name in enumerate(PAPERS):
                add(
                    name,
                    "desk" if tick < 6 else "dustpan",
                    "paper",
                    "table" if tick < 6 else "floor",
                )
                if 1 <= tick < 13:
                    add(name, "brush", "paper", "bristles", (-1, 0, 0), y=30 * (i - 1))
            for link in LINKS:
                if "_DIP_" in link:
                    add(
                        link,
                        "brush" if link.startswith("right") else "dustpan",
                        "pad",
                        "handle",
                        kind="soft",
                    )
        rows.append(r)
    return rows


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.rows = fixture()

    def audit(self):
        return check(self.rows, np.zeros((5, 3)), LINKS)

    def test_boundary(self):
        self.assertEqual(self.audit()["retained_s"], 1.0)
        self.rows.pop()
        with self.assertRaisesRegex(RuntimeError, "Short retention"):
            self.audit()

    def test_wrong_pose(self):
        for side in [0, 1]:
            r = self.rows[4]
            orig = r.palms.copy()
            r.palms[0, side, 3:] = [0, -0.70710678, 0, 0.70710678]
            with self.assertRaisesRegex(RuntimeError, "Palm"):
                self.audit()
            r.palms = orig
        r.right_grip[0] = r.right_grip[0, ::-1]
        with self.assertRaisesRegex(RuntimeError, "Reversed"):
            self.audit()
        r.right_grip[0] = r.right_grip[1]
        r.palms[2, 1, 1] += 0.06
        with self.assertRaisesRegex(RuntimeError, "midpoint"):
            self.audit()

    def test_contact_counterexamples(self):
        for pair, index, value, error in [
            (("waste_1", "brush"), 13, "cap", "Non-bristle"),
            (("waste_2", "brush"), 2, "right_index_DIP_Link", "Hand touched"),
            (("waste_3", "brush"), 2, "waste_2", "Paper collision"),
            (("waste_1", "brush"), 4, 0, "No direct"),
            (("dustpan", "desk"), 4, 0, "grounded"),
            (("brush", "desk"), 4, 0, "Bristles off"),
            (("right_thumb_DIP_Link", "brush"), 7, 10, "multi-finger"),
            (("right_thumb_DIP_Link", "brush"), 6, 190, "multi-finger"),
            (("right_thumb_DIP_Link", "brush"), 3, "rigid", "multi-finger"),
            (("left_thumb_DIP_Link", "dustpan"), 3, "rigid", "multi-finger"),
            (("waste_3", "dustpan"), 13, "rail0", "floor support"),
            (("waste_1", "dustpan"), 2, "desk", "floor support"),
        ]:
            with self.subTest(pair=pair, error=error):
                self.rows = fixture()
                for row in self.rows:
                    for c in row.contacts:
                        if tuple(c[1:3]) == pair:
                            c[index] = value
                with self.assertRaisesRegex(RuntimeError, error):
                    self.audit()

    def test_rollback(self):
        self.rows[-1].poses[1, 3, 0] = 0.001
        with self.assertRaisesRegex(RuntimeError, "rollback"):
            self.audit()

    def test_public_limits(self):
        for a, b, depth, height in [
            ("link0", "link1", 0, 1),
            ("link1", "desk", 0, 1),
            ("brush", "desk", 0.501, 1),
            ("brush", "desk", 0, 1.271),
        ]:
            with self.assertRaises(RuntimeError):
                verify_motion(height, {(a, b, "rigid"): depth}, LINKS)
        p = self.rows[0].poses.copy()
        p[3, 1, 2] -= 0.00051
        with self.assertRaisesRegex(RuntimeError, "below desk"):
            verify_heights(p, [np.vstack([np.eye(3), np.zeros(3)])] * 5)

    def test_registration(self):
        self.assertIs(TASKS[NAME], Sweep)
        self.assertIn("slide_utility_knife", TASKS)
        self.assertEqual(PAIRS[Sweep.target], BODIES[:2])
        q = plan(SimpleNamespace(home=np.stack([HOME] * 2), bounds=np.tile([-4, 4], (2, 28, 1))))
        self.assertEqual(len(q), 656)
        np.testing.assert_allclose(q[-1][1], np.tile(HOME, 2), atol=1e-6)

    def test_assets(self):
        physics = Usd.Stage.Open(str(ROOT / "models" / (NAME + "_physics.usdc")))
        scene = Usd.Stage.Open(str(ROOT / "scenes" / (NAME + ".usda")))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in physics.Traverse()))
        mat = UsdPhysics.MaterialAPI(physics.GetPrimAtPath("/Surface"))
        np.testing.assert_allclose(
            [
                mat.GetStaticFrictionAttr().Get(),
                mat.GetDynamicFrictionAttr().Get(),
                mat.GetRestitutionAttr().Get(),
            ],
            [0.95, 0.85, 0],
        )
        for name, mass in zip(BODIES, [0.11, 0.08, 0.0009, 0.0012, 0.0008], strict=True):
            p = physics.GetPrimAtPath("/" + name)
            self.assertTrue(p.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get())
            self.assertAlmostEqual(UsdPhysics.MassAPI(p).GetMassAttr().Get(), mass)
            self.assertEqual(p.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertFalse(p.GetAttribute("physxRigidBody:disableGravity").Get())
            displayed = scene.GetPrimAtPath("/World/Objects/" + name)
            self.assertEqual(set(displayed.GetChildrenNames()), set(p.GetChildrenNames()))
            self.assertEqual(
                displayed.GetAttribute("xformOp:transform").Get(),
                p.GetAttribute("xformOp:transform").Get(),
            )
            for c in p.GetChildren():
                self.assertTrue(c.HasAPI(UsdPhysics.CollisionAPI))
                self.assertAlmostEqual(
                    c.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(c.GetAttribute("physxCollision:restOffset").Get(), 0)
                v = scene.GetPrimAtPath("/World/Objects" + str(c.GetPath()))
                for attr in ("points", "faceVertexIndices", "faceVertexCounts"):
                    self.assertEqual(c.GetAttribute(attr).Get(), v.GetAttribute(attr).Get())
                dirs = np.random.default_rng(28).normal(size=(3, 128))

                def extent(mesh, dirs=dirs):
                    return (np.array(mesh.GetAttribute("points").Get()) @ dirs).max(0)

                np.testing.assert_allclose(extent(c), extent(v), atol=1e-7)

    def test_construction(self):
        stage = Usd.Stage.Open(str(ROOT / "models" / (NAME + ".usdc")))
        objects = stage.GetPrimAtPath("/World/Objects")
        brush = objects.GetChild("brush")
        bundles = [p for p in brush.GetChildren() if p.GetName().startswith("bristles_")]
        self.assertEqual(len(bundles), 66)
        self.assertEqual(Sweep.actions, ("Sweep into Pan",))
        widths, prints = set(), set()
        for name in PAPERS:
            item = objects.GetChild(name)
            self.assertTrue(any(p.GetName().startswith("crease_") for p in item.GetChildren()))
            core = item.GetChild("paper")
            widths.add(round(np.ptp(np.asarray(core.GetAttribute("points").Get())[:, 0]) * 1000))
            uv = np.asarray(core.GetAttribute("primvars:st").Get())
            prints.add(int(6 * uv[:, 1].mean()))
        self.assertEqual(len(widths), 3)
        self.assertEqual(len(prints), 3)

    def test_mt(self):
        samples = []
        regions = {
            side: [f + "_tip" for f in FINGERS] + ["other"] * 446 for side in ("left", "right")
        }
        for i in range(37):
            sample = {"frame": i, "tick": min(20, 2 * max(0, i - 10)), "max_stage_matrix_error": 0}
            for side, tool in zip(regions, BODIES[:2], strict=True):
                sample[side] = {
                    "targets": ["/World/Objects/" + tool],
                    "depth_mm": [1] * 5,
                    "pressure": [1] * 451,
                }
            samples.append(sample)

        def audit():
            return verify_mt(samples, regions, {"first_push_step": 16, "withdrawn_step": 144}, 20)

        self.assertEqual(audit()["right"]["min_digits"], 5)
        samples[13]["tick"] += 2
        with self.assertRaisesRegex(RuntimeError, "desynchronization"):
            audit()
        samples[13]["tick"] -= 2
        samples[13]["left"]["pressure"] = [0] * 451
        with self.assertRaisesRegex(RuntimeError, "multi-finger"):
            audit()
        samples[13]["left"]["pressure"] = [1] * 451
        samples[13]["right"]["depth_mm"] = [1, 1, 0, 0, 0]
        with self.assertRaisesRegex(RuntimeError, "multi-finger"):
            audit()


if __name__ == "__main__":
    unittest.main()
