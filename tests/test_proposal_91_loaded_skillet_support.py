"""Scans, bilateral load sharing and native MT evidence for the skillet carry."""

import copy
import unittest

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, LoadedSkillet
from revobench.tabletop import verify_skillet as vs


class Scans(unittest.TestCase):
    def test_free_bodies_and_matching_meshes(self):
        self.assertIs(TASKS[vs.TASK], LoadedSkillet)
        self.assertEqual(PAIRS[LoadedSkillet.target], ("skillet", "skillet"))
        stage = Usd.Stage.Open(str(vs.MODELS / f"{vs.TASK}_physics.usdc"))
        scene = Usd.Stage.Open(str(vs.MODELS.parent / "scenes" / f"{vs.TASK}.usda"))
        for layer, base in ((stage, "/Objects"), (scene, "/World/Objects")):
            self.assertEqual(set(layer.GetPrimAtPath(base).GetChildrenNames()), set(vs.BODIES))
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse()))
        self.assertEqual(len(vs.reporting_names()), 66)
        for i, name in enumerate(vs.BODIES):
            body = stage.GetPrimAtPath("/Objects/" + name)
            obj = scene.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertFalse(body.GetAttribute("physics:kinematicEnabled").Get())
            self.assertFalse(body.GetAttribute("physxRigidBody:disableGravity").Get())
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), vs.MASSES[i])
            for key in ("angularDamping", "linearDamping"):
                self.assertFalse(
                    body.GetAttribute("physxRigidBody:" + key).HasAuthoredValueOpinion()
                )
            self.assertEqual(body.GetChildrenNames(), obj.GetChildrenNames())
            self.assertEqual(len(body.GetChildren()), (81, 6, 1)[i])
            np.testing.assert_allclose(
                UsdGeom.Xformable(obj).GetLocalTransformation(),
                UsdGeom.Xformable(body).GetLocalTransformation(),
            )
            triangles = 0
            for shape in body.GetChildren():
                rendered = obj.GetChild(shape.GetName())
                self.assertTrue(rendered.IsA(UsdGeom.Mesh))
                self.assertTrue(shape.GetAttribute("physics:collisionEnabled").Get())
                self.assertEqual(shape.GetAttribute("physics:approximation").Get(), "convexHull")
                self.assertEqual(shape.GetAttribute("physxCollision:restOffset").Get(), 0)
                self.assertAlmostEqual(
                    shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                (binding,) = shape.GetRelationship("material:binding:physics").GetTargets()
                mat = stage.GetPrimAtPath(binding)
                friction = [
                    mat.GetAttribute("physics:" + k).Get()
                    for k in ("staticFriction", "dynamicFriction", "restitution")
                ]
                expected = (
                    vs.FLOOR if shape.GetName() == "floor_000" else (vs.GRIP, vs.FRUIT, vs.STONE)[i]
                )
                np.testing.assert_allclose(friction, expected)
                for attr in ("points", "faceVertexCounts", "faceVertexIndices"):
                    np.testing.assert_array_equal(
                        shape.GetAttribute(attr).Get(), rendered.GetAttribute(attr).Get()
                    )
                triangles += len(shape.GetAttribute("faceVertexCounts").Get())
            self.assertEqual(triangles, (16384, 16384, 17984)[i])
        pan, fruit, stone = vs.geometry()
        np.testing.assert_allclose(np.ptp(pan, axis=0), [460.11, 265.54, 87.71], atol=0.01)
        np.testing.assert_allclose(np.ptp(fruit, axis=0), [60.59, 59.30, 53.02], atol=0.01)
        np.testing.assert_allclose(np.ptp(stone, axis=0), [159.69, 160, 9.86], atol=0.01)


def example(progress=1):
    """A short synthetic trace in SI units with no action or phase labels."""
    n = 2560
    lift, land = 251, 1440
    t = np.arange(n)
    pos = np.tile(vs.START, (n, 1, 1))
    u = np.interp(t, [550, 1130], [0, progress])
    pos[:, :2, :2] += u[:, None, None] * (vs.START[2, :2] - vs.START[0, :2])
    pos[:, :2, 2] += np.interp(t, [lift, 550, 1130, land], [0, 24, 24, 9.86])[:, None]
    poses = np.zeros((n, 3, 7))
    poses[:, :, :3] = vs.DESK + pos / 1000
    poses[:, :, 6] = 1
    names = sorted(vs.reporting_names())
    links = np.zeros((n, 66, 7))
    links[:, :, 6] = 1
    contacts, friction = [], []
    for j, (pan, lemon, stone) in enumerate(poses[:, :, :3]):
        if j < lift or j >= land:
            support = "desk" if j < lift else "coaster"
            contacts.append(
                (
                    j + 1,
                    "skillet",
                    support,
                    "rigid",
                    5.49,
                    0.01,
                    *pan,
                    0,
                    0,
                    1,
                    "floor_000",
                    "scan_000",
                )
            )
        contacts.append(
            (
                j + 1,
                "lemon",
                "skillet",
                "rigid",
                0.83,
                0.02,
                *(lemon - [0, 0, 0.026]),
                0,
                0,
                1,
                "scan_000",
                "floor_000",
            )
        )
        contacts.append(
            (j + 1, "coaster", "desk", "rigid", 3.4, 0.01, *stone, 0, 0, 1, "scan_000", "mesh")
        )

    mount = Rotation.from_euler("z", vs.YAW, degrees=True)
    for i, side in enumerate(vs.SIDES):
        links[:, names.index(("Link4_L", "Link4_R")[i]), 2] = 1.15
        palm = links[:, names.index(side + "_hand_base_link")]
        palm[:, :3] = [(2 * i - 1) * 0.40, 0.35, 1.1]
        palm[:, 3:] = Rotation.from_matrix([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).as_quat()
        local = (
            [(0, 126, 54), (-27, 129, 27), (0, 132, 25), (25, 130, 26)],
            [(220, -18, 69), (213, 8, 63), (240, 8, 64)],
        )[i]
        for d, p in enumerate(local):
            link = f"{side}_{vs.DIGITS[d]}_DIP_Link"
            point = poses[:, 0, :3] + mount.apply(p) / 1000
            normal = [0, -1 if d == 0 else 1, 0] if i == 0 else [0, 0.8 if d else -0.8, -0.6]
            part = "handle_102" if i else "wall_045"
            links[:, names.index(link), :3] = point + 0.02 * np.array(normal)
            for j in range(lift - 12, land + 24):
                contacts.append(
                    (j + 1, link, "skillet", "soft", 2, 0.9, *point[j], *normal, "pad", part)
                )
                if not i and d:
                    friction.append(
                        (j + 1, link, "skillet", "soft", *point[j], 0, 0, -1.2 / vs.HZ, "pad", part)
                    )
    return {
        "steps": n,
        "plan_ticks": n // vs.SUBSTEPS,
        "names": names,
        "poses": poses,
        "links": links,
        "contacts": contacts,
        "friction": friction,
        "masses": vs.MASSES,
        "materials": [[vs.FLOOR] + [vs.GRIP] * 80, [vs.FRUIT] * 6, [vs.STONE]],
    }


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = example()

    def reject(self, message, **changes):
        with self.assertRaisesRegex(RuntimeError, message):
            vs.verify(**(self.trace | changes))

    def test_loaded_transfer(self):
        result = vs.verify(**self.trace)
        self.assertEqual(result["skillet"]["min_fingers"], [4, 3])
        self.assertAlmostEqual(result["skillet"]["travel_mm"], np.hypot(215, 6))
        self.assertAlmostEqual(result["skillet"]["mean_lower_net_N"], 3.6)
        self.assertEqual(result["skillet"]["settled_s"], 2)

    def test_single_bad_substep(self):
        contacts = self.trace["contacts"]
        for step, link, message in (
            (800, "right_thumb", "multi-finger"),
            (800, "left_ring", "lower exterior"),
            (1441, "left_", "before bottom support"),
        ):
            with self.subTest(link=link):
                self.reject(
                    message,
                    contacts=[r for r in contacts if not (r[0] == step and r[1].startswith(link))],
                )
        # A hand squeezing without supporting weight cannot pass.
        self.reject("upward load", friction=[r for r in self.trace["friction"] if r[0] != 825])
        # A first impact before release followed by a bounce is insufficient.
        self.reject(
            "before coaster",
            contacts=[r for r in contacts if not (r[0] == 1470 and r[1] == "skillet")],
        )

    def test_contacts_and_posture(self):
        contacts = self.trace["contacts"]
        for a, b, error in (
            ("left_index_DIP_Link", "desk", "hit the table"),
            ("Link4_R", "Link4_L", "self-collision"),
            ("Link4_L", "lemon", "Unexpected robot contact"),
            ("lemon", "desk", "Lemon touched"),
        ):
            self.reject(
                error,
                contacts=contacts
                + [(70, a, b, "rigid", 1, 0.1, *vs.DESK, 0, 0, 1, "mesh", "mesh")],
            )
        row = list(contacts[0])
        row[5] = 0.501
        self.reject("Rigid penetration", contacts=[tuple(row), *contacts[1:]])
        links = self.trace["links"].copy()
        links[500, self.trace["names"].index("Link4_L"), 2] = 1.271
        self.reject("Elbow height", links=links)
        for side in vs.SIDES:
            links = self.trace["links"].copy()
            links[500, self.trace["names"].index(side + "_hand_base_link"), 3:] = (
                Rotation.from_euler("y", -90, degrees=True).as_quat()
            )
            self.reject("Palm turned up", links=links)

    def test_short_travel_and_rolling_lemon(self):
        self.reject("200 mm", **example(0.9))
        for displacement, error in ((0.056, "half-radius"), (0.002, "Unsettled objects")):
            poses = self.trace["poses"].copy()
            poses[:, 1, 0] += np.interp(
                np.arange(len(poses)),
                [820, 990, 1140] if displacement > 0.01 else [1800, 1970, 2120],
                [0, displacement, 0],
            )
            self.reject(error, poses=poses)
        pos = (poses[:, :, :3] - vs.DESK) * 1000
        rot = np.tile(np.eye(3), (len(pos), 3, 1, 1))
        rot[700, 0] = Rotation.from_euler("x", 3.01, degrees=True).as_matrix()
        with self.assertRaisesRegex(RuntimeError, "tilt"):
            vs.balance(pos, rot)

    def test_mt_needs_matching_fingers_in_the_same_tick(self):
        ticks = 256
        result = {"skillet": {"lift_step": 401, "land_step": 801}}
        regions = {s: [f + "_tip" for f in vs.DIGITS] + ["palm"] * 446 for s in vs.SIDES}
        samples = []
        for t in range(1, ticks + 1):
            active = int(50 < t <= 100)
            hand = {
                "targets": ["/World/Objects/skillet"],
                "depth_mm": [active] * 3 + [0] * 2,
                "pressure": [active] * 3 + [0] * 448,
            }
            samples.append(
                {
                    "tick": t,
                    "step": t * 8,
                    "matrix_error": 0,
                    "read_at": dict.fromkeys(vs.SIDES, t),
                    "left": hand,
                    "right": copy.deepcopy(hand),
                }
            )
        stats = vs.verify_mt(samples, regions, result, ticks)
        self.assertEqual(stats["left"]["min_fingers"], 3)
        samples[52]["left"]["pressure"][2:4] = [0, 1]
        with self.assertRaisesRegex(RuntimeError, "three-finger"):
            vs.verify_mt(samples, regions, result, ticks)
        samples[52]["left"]["pressure"][2:4] = [1, 0]
        samples[52]["right"]["depth_mm"][0] = 0.15
        with self.assertRaisesRegex(RuntimeError, "three-finger"):
            vs.verify_mt(samples, regions, result, ticks)
        samples[52]["right"]["depth_mm"][0] = 1
        samples[52]["read_at"]["right"] -= 1
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            vs.verify_mt(samples, regions, result, ticks)
        samples[52]["step"] -= 1
        with self.assertRaisesRegex(RuntimeError, "out of sync"):
            vs.verify_mt(samples, regions, result, ticks)
