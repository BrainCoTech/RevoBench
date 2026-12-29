"""Exercise the free closure geometry and measurement-only acceptance gates."""

import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, Unscrew
from revobench.tabletop.verify_unscrew import (
    BODIES,
    CAP_BASE,
    CAP_RADIUS,
    DIGITS,
    GRIP,
    HZ,
    LUG_BOTTOM,
    LUG_HEIGHT,
    MASSES,
    MODELS,
    ORIGIN,
    PLAY,
    RADIUS,
    REST,
    RISE,
    SIDES,
    TASK,
    THREAD,
    WATER_ML,
    reporting_names,
    verify,
    verify_mt,
    vertices,
)


def attr(prim, name):
    return prim.GetAttribute(name).Get()


class ClosureAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Usd.Stage.Open(str(MODELS / f"{TASK}_physics.usdc"))
        cls.visible = Usd.Stage.Open(str(MODELS.parent / "scenes" / f"{TASK}.usda"))

    def test_registered_free_pair(self):
        self.assertIs(TASKS[TASK], Unscrew)
        self.assertEqual(Unscrew.actions, ("Unscrew bottle cap",))
        self.assertEqual(PAIRS[Unscrew.target], BODIES)
        self.assertEqual(Unscrew.robot, "tabletop_revotron")
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in self.stage.Traverse()))
        bodies = [p for p in self.stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.assertEqual({p.GetName() for p in bodies if p.GetName() != "Table"}, set(BODIES))
        for name, mass in zip(BODIES, MASSES, strict=True):
            obj = self.stage.GetPrimAtPath("/Objects/" + name)
            self.assertTrue(attr(obj, "physics:rigidBodyEnabled"))
            self.assertIs(attr(obj, "physics:kinematicEnabled"), False)
            self.assertFalse(attr(obj, "physxRigidBody:disableGravity"))
            self.assertEqual(attr(obj, "physxRigidBody:sleepThreshold"), 0)
            self.assertEqual(attr(obj, "physxContactReport:threshold"), 0)
            self.assertAlmostEqual(attr(obj, "physics:mass"), mass)
            self.assertNotIn(
                "physics:filteredPairs", [r.GetName() for r in obj.GetAuthoredRelationships()]
            )

    def test_identical_meshes_materials_and_full_scale(self):
        for i, name in enumerate(BODIES):
            phys = self.stage.GetPrimAtPath("/Objects/" + name)
            vis = self.visible.GetPrimAtPath("/World/Objects/" + name)
            self.assertEqual(
                {c.GetName() for c in phys.GetChildren()}, {c.GetName() for c in vis.GetChildren()}
            )
            np.testing.assert_allclose(
                UsdGeom.XformCache().GetLocalToWorldTransform(phys),
                UsdGeom.XformCache().GetLocalToWorldTransform(vis),
            )
            for shape in phys.GetChildren():
                key = shape.GetName()
                visible = vis.GetChild(key)
                self.assertTrue(shape.IsA(UsdGeom.Mesh) and visible.IsA(UsdGeom.Mesh))
                self.assertTrue(attr(shape, "physics:collisionEnabled"))
                self.assertEqual(attr(shape, "physics:approximation"), "convexHull")
                self.assertAlmostEqual(attr(shape, "physxCollision:contactOffset"), 0.00025)
                self.assertEqual(attr(shape, "physxCollision:restOffset"), 0)
                for field in ("points", "faceVertexCounts", "faceVertexIndices"):
                    np.testing.assert_array_equal(attr(visible, field), attr(shape, field))
                (mat,) = shape.GetRelationship("material:binding:physics").GetTargets()
                material = self.stage.GetPrimAtPath(mat)
                smooth = key.startswith(("neck_", "upper_", "lower_", "lug_", "stop_", "crown"))
                expected = THREAD if smooth else GRIP
                np.testing.assert_allclose(
                    [
                        attr(material, "physics:" + field)
                        for field in ("staticFriction", "dynamicFriction", "restitution")
                    ],
                    [*expected, 0],
                )
            points = vertices()[i]
            self.assertAlmostEqual(
                np.linalg.norm(points[:, :2], axis=1).max(), (RADIUS, CAP_RADIUS)[i], places=4
            )

    def test_mass_distribution_and_hollow_cap(self):
        bottle = self.stage.GetPrimAtPath("/Objects/bottle")
        cap = self.stage.GetPrimAtPath("/Objects/cap")
        self.assertAlmostEqual(attr(bottle, "physics:mass") - WATER_ML * 0.998e-3, 0.025)
        for body, centre, axial in ((bottle, 0.082, 2.33e-4), (cap, 0.01465, 1.91e-6)):
            np.testing.assert_allclose(
                attr(body, "physics:centerOfMass"), [0, 0, centre], atol=0.0002
            )
            ix, iy, iz = attr(body, "physics:diagonalInertia")
            self.assertAlmostEqual(ix, iy, places=9)
            self.assertTrue(0 < iz < 2 * ix)
            self.assertAlmostEqual(iz / axial, 1, delta=0.01)
        volume = sum(ConvexHull(np.asarray(attr(p, "points"))).volume for p in cap.GetChildren())
        self.assertAlmostEqual(attr(cap, "physics:mass") / volume, 910, delta=0.1)
        self.assertTrue(0.20 <= THREAD[1] <= THREAD[0] <= 0.35)
        self.assertTrue(0.90 <= GRIP[1] <= GRIP[0] <= 0.95)

    def test_mould_and_wrap(self):
        bottle = self.visible.GetPrimAtPath("/World/Objects/bottle")
        cap = self.visible.GetPrimAtPath("/World/Objects/cap")
        for body, prefix, count in (
            (bottle, "foot_", 8),
            (bottle, "support_", 48),
            (bottle, "seal_", 48),
            (bottle, "neck_", 48),
            (cap, "knurl_", 72),
        ):
            self.assertEqual(
                sum(p.GetName().startswith(prefix) for p in body.GetChildren()), count
            )
        for prim in (bottle.GetChild("barrel"), cap.GetChild("crown")):
            normals = np.array(attr(prim, "normals"))
            self.assertEqual(len(normals), len(attr(prim, "faceVertexIndices")))
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
        wrap = np.array(attr(bottle.GetChild("barrel"), "primvars:st")).reshape(-1, 3, 2)
        self.assertTrue(((wrap >= 0) & (wrap <= 1)).all())
        # Every outside triangle covers a single meridian, even at the back seam.
        outside = wrap[np.ptp(wrap[:, :, 1], axis=1) > 0]
        self.assertEqual(len(outside), 2 * 64)
        np.testing.assert_allclose(np.ptp(outside[:, :, 0], axis=1), 1 / 64)
        with Image.open(MODELS.parent / "textures" / f"{TASK}.png") as atlas:
            self.assertEqual(atlas.size, (4096, 2048))

    def test_straight_pull_intersects_all_three_retaining_rails(self):
        def hull(path):
            return ConvexHull(
                np.array(attr(self.stage.GetPrimAtPath("/Objects/" + path), "points")) * 1000
            )

        def inside(shape, point):
            return np.all(shape.equations[:, :3] @ point + shape.equations[:, 3] < -0.001)

        for i in range(3):
            lug = hull(f"cap/lug_{i}")
            rail = hull(f"bottle/upper_{i}_1")
            turn = Rotation.from_euler("z", 120 * i, degrees=True)
            # One common interior point proves penetration, even if the
            # meshes share no vertices. At rest that same lug lies below the rail.
            p = turn.apply([15.3, 0.7, LUG_BOTTOM + LUG_HEIGHT - 0.3])
            self.assertTrue(inside(lug, p))
            self.assertFalse(inside(rail, p + [0, 0, CAP_BASE]))
            self.assertTrue(inside(rail, p + [0, 0, CAP_BASE + PLAY + 1]))
            released = Rotation.from_euler("z", 55, degrees=True).apply(lug.points)
            self.assertTrue(np.all((released @ turn.as_matrix())[:, 1] > 10))
            for j in range(5):
                lower = hull(f"bottle/lower_{i}_{j}")
                z = lower.points[:, 2]
                self.assertAlmostEqual(z[5] - z[1], RISE * 9, places=4)


def fixture():
    # A synthetic positive trace with overlapping grips, a pitched turn,
    # vertical clearance, lateral transfer and a quiet last two seconds.
    n = 2880
    t = np.arange(n)
    yaw = np.interp(t, [650, 970], [0, 55])
    angle = Rotation.from_euler("z", yaw, degrees=True)
    pos = np.zeros((n, 2, 3))
    pos[:, 1, 2] = CAP_BASE + yaw * RISE
    pos[970:1071, 1, 2] = np.linspace(pos[970, 1, 2], 242, 101)
    pos[1070:1321, 1, 2] = 242
    pos[:, 1, 0] = np.interp(t, [1070, 1320], [0, 155])
    u = np.clip((t - 1320) / 390, 0, 1)
    pos[1320:, 1, 2] = (242 * (1 - 3 * u**2 + 2 * u**3))[1320:]
    poses = np.zeros((n, 2, 7))
    poses[:, :, :3] = ORIGIN + pos / 1000
    poses[:, 0, 6] = 1
    poses[:, 1, 3:] = angle.as_quat()
    names = sorted(reporting_names())
    links = np.zeros((n, len(names), 7))
    links[:, :, 6] = 1
    for suffix in "LR":
        links[:, names.index("Link4_" + suffix), 2] = 1.05
    left = links[:, names.index("left_hand_base_link")]
    right = links[:, names.index("right_hand_base_link")]
    left[:, 3:] = Rotation.from_euler("x", -90, degrees=True).as_quat()
    right[:, 3:] = (angle * Rotation.from_euler("y", 90, degrees=True)).as_quat()
    contacts = []
    for k in range(n):
        contacts.append(
            (k + 1, "bottle", "desk", "rigid", 4, 0, "foot_0", "table", *ORIGIN, 0, 0, 1)
        )
        if k < 970:
            contacts.append(
                (k + 1, "cap", "bottle", "rigid", 0.1, 0, "lug_0", "lower_0_1", *ORIGIN, 0, 0, 1)
            )
        if k >= 1710:
            contacts.append(
                (k + 1, "cap", "desk", "rigid", 0.1, 0, "knurl_4", "table", *ORIGIN, 0, 0, 1)
            )
    for i, (a, b) in enumerate([(480, 1830), (590, 1750)]):
        for digit, offset in zip(
            ("thumb", "middle", "ring"), ((0, -1, 0), (-0.3, 1, 0), (0.3, 1, 0)), strict=True
        ):
            name = f"{SIDES[i]}_{digit}_DIP_Link"
            pad = links[:, names.index(name)]
            axis = np.tile(offset, (n, 1)).astype(float)
            axis /= np.linalg.norm(axis, axis=1)[:, None]
            if i:
                axis = angle.apply(axis)
            pad[a:b, :3] = poses[a:b, i, :3] + 0.04 * axis[a:b]
            for k in range(a, b):
                contacts.append(
                    (
                        k + 1,
                        name,
                        BODIES[i],
                        "soft",
                        0.2,
                        0.8,
                        "pad",
                        ("barrel", "knurl_3")[i],
                        *poses[k, i, :3],
                        *axis[k],
                    )
                )
    return {
        "poses": poses,
        "links": links,
        "names": names,
        "contacts": contacts,
        "steps": n,
        "masses": MASSES,
        "materials": [[[*THREAD, 0], [*GRIP, 0]]] * 2,
    }


class Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()
        cls.result = verify(**cls.data)

    def check_failure(self, message, **change):
        with self.assertRaisesRegex(RuntimeError, message):
            verify(**{**self.data, **change})

    def test_measured_substep_limits(self):
        # A single out-of-range fetch between commands must fail immediately.
        for joint, position, speed, reason in (
            (27, -1.01, 0, "Measured joint limit"),
            (28, 0, -2.01, "Measured joint speed"),
            (4, -0.94, 0, "Wrist near limit"),
            (34, 0.94, 0, "Wrist near limit"),
        ):
            with self.subTest(joint=joint):
                q = np.zeros((1, 56))
                dq = np.zeros_like(q)
                hand = SimpleNamespace(
                    get_link_transforms=lambda: self.data["links"][:1],
                    get_dof_positions=lambda q=q: q,
                    get_dof_velocities=lambda dq=dq: dq,
                    get_dof_max_velocities=lambda: np.full((1, 56), 2.0),
                )
                task = Unscrew.__new__(Unscrew)
                task.robot = SimpleNamespace(
                    hand=hand,
                    ids=np.arange(56).reshape(2, 28),
                    bounds=np.broadcast_to([-1.0, 1.0], (2, 28, 2)),
                    sim=SimpleNamespace(get_contact_report=lambda: ([], [])),
                    clock=1,
                )
                task.read = lambda: self.data["poses"][0]
                task.samples, task.links = [], []
                task.joint_margin = np.full((2, 28), np.inf)
                task.sample()
                task.robot.clock = 2
                q[0, joint], dq[0, joint] = position, speed
                with self.assertRaisesRegex(RuntimeError, reason):
                    task.sample()

    def test_pitch_grip_and_free_rest(self):
        r = self.result
        self.assertAlmostEqual(r["turn_deg"], 55)
        self.assertLess(r["thread_exit_step"], r["release_step"])
        self.assertLess(r["release_step"], r["mouth_clear_step"])
        self.assertGreater(r["gap_lower_bound_mm"], 100)
        self.assertEqual(r["rest_seconds"], 2)
        self.assertEqual(r["safety"]["robot_links_reporting"], 66)
        self.assertEqual(r["safety"]["rigid_limit_mm"], 0.5)
        self.assertEqual(r["safety"]["elbow_limit_m"], 1.27)

    def test_pull_clockwise_or_joint_rotation(self):
        for sign in (0, -1, 1):
            poses = self.data["poses"].copy()
            if sign == 1:
                poses[:, 0, 3:] = poses[:, 1, 3:]
            else:
                poses[:, 1, 5] *= sign
            if sign == 0:
                poses[:, 1, 6] = 1
            self.check_failure("No CCW motion", poses=poses)

    def test_pitch_and_contact_evidence(self):
        poses = self.data["poses"].copy()
        poses[700:900, 1, 2] += np.sin(np.linspace(0, np.pi, 200)) * 0.003
        self.check_failure("pitch", poses=poses)
        contacts = [
            c for c in self.data["contacts"] if not (c[0] > HZ and c[1:3] == ("cap", "bottle"))
        ]
        self.check_failure("helical ramp", contacts=contacts)

    def test_support_and_continuous_grip(self):
        for key, msg in [
            ("bottle", "bottle support"),
            ("left_ring_DIP_Link", "left grasp"),
            ("right_middle_DIP_Link", "right grasp"),
        ]:
            rows = [r for r in self.data["contacts"] if r[:2] != (900, key)]
            self.check_failure(msg, contacts=rows)

    def test_drift_liftoff_separation_and_settling(self):
        for axis, delta, msg in [(0, 0.021, "drift"), (2, 0.001, "off table")]:
            poses = self.data["poses"].copy()
            poses[500:700, 0, axis] += delta * np.sin(np.linspace(0, np.pi, 200))
            self.check_failure(msg, poses=poses)
        poses = self.data["poses"].copy()
        poses[:, 1, 0] = ORIGIN[0] + 0.39 * (poses[:, 1, 0] - ORIGIN[0])
        links = self.data["links"].copy()
        for digit in ("thumb", "middle", "ring"):
            index = self.data["names"].index(f"right_{digit}_DIP_Link")
            links[590:1750, index, 0] += poses[590:1750, 1, 0] - self.data["poses"][590:1750, 1, 0]
        self.check_failure("too close", poses=poses, links=links)
        poses = self.data["poses"].copy()
        poses[-REST - 1, 1, 0] += 0.00051
        self.check_failure("settle", poses=poses)

    def test_self_collision_table_collision_rigid_overlap(self):
        for a, b, d, msg in [
            ("Link4_L", "Link6_R", 0, "self-collision"),
            ("desk", "Link6_R", 0, "hit the table"),
            ("bottle", "desk", 0.51, "Rigid penetration"),
        ]:
            row = (720, a, b, "rigid", 1, d, "foot", "table", *ORIGIN, 0, 0, 1)
            self.check_failure(msg, contacts=[*self.data["contacts"], row])

    def test_hand_posture_elbow_and_return(self):
        for name, axis, deg, msg in [
            ("left_hand_base_link", "x", 90, "Thumb web"),
            ("right_hand_base_link", "y", -90, "Palm turned up"),
        ]:
            links = self.data["links"].copy()
            links[800, self.data["names"].index(name), 3:] = Rotation.from_euler(
                axis, deg, degrees=True
            ).as_quat()
            self.check_failure(msg, links=links)
        links = self.data["links"].copy()
        links[800, self.data["names"].index("Link4_L"), 2] = 1.271
        self.check_failure("Elbow", links=links)
        links = self.data["links"].copy()
        links[-REST - 1, self.data["names"].index("right_hand_base_link"), 0] = 0.01
        self.check_failure("Withdraw", links=links)

    def test_mt_requires_synchronous_depth_and_pressure_on_same_fingers(self):
        steps = np.arange(16, self.data["steps"] + 1, 16)
        depth = np.zeros((len(steps), 2, 5))
        depth[29:115, :, [0, 2, 3]] = 0.8
        pressure = np.zeros((len(steps), 2, 451))
        pressure[:, :, :5] = depth
        regions = {s: [d + "_tip" for d in DIGITS] + ["palm"] * 446 for s in SIDES}

        def check():
            return verify_mt(steps, depth, pressure, regions, self.result)

        self.assertEqual(check()["left"]["min_digits"], 3)
        for j in range(2):
            depth[67, j, 2] = 0.15
            with self.assertRaisesRegex(RuntimeError, "three-finger"):
                check()
            depth[67, j, 2] = 0.8
            pressure[67, j, 3] = 0
            with self.assertRaisesRegex(RuntimeError, "three-finger"):
                check()
            pressure[67, j, 3] = 0.8
        steps[56] += 16
        with self.assertRaisesRegex(RuntimeError, "out-of-sync"):
            check()
