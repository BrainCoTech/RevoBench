"""Independent hinge-chain, contact, posture and MT counterexamples."""

import unittest

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, UnrollBambooMat
from revobench.tabletop.safety import RIGID_MM, SHOULDER_M
from revobench.tabletop.verify_unroll_bamboo_mat import (
    BAMBOO,
    BODIES,
    DAMPING,
    DIGITS,
    GAP,
    HZ,
    LEAD,
    LIMIT,
    MASS,
    MODELS,
    ORIGIN,
    PIN,
    PITCH,
    RADIUS,
    SIDES,
    SPAN,
    STIFFNESS,
    SUBSTEPS,
    TASK,
    THICK,
    check_flat,
    reporting_names,
    verify,
    verify_mt,
)


def chain(angles):
    """Walk the pin line from a planted leading strip, using radians and mm."""
    pitch = np.cumsum(np.pad(angles, ((0, 0), (1, 0))), axis=1)
    q = Rotation.from_euler("x", pitch.ravel()).as_quat().reshape(*pitch.shape, 4)
    y = np.stack([np.zeros_like(pitch), np.cos(pitch), np.sin(pitch)], axis=-1)
    z = np.cross([1, 0, 0], y)
    pin = [0, -PITCH / 2, THICK / 2 + PIN] + np.cumsum(y * PITCH, axis=1)
    xyz = ORIGIN + (pin - PITCH / 2 * y - PIN * z) / 1000
    return np.concatenate((xyz, q), axis=-1)


def unwind(ticks, released):
    """Analytic release of successive hinges, independent of the robot plan."""
    hinge = np.arange(1, len(BODIES) - 1)
    radius = np.sqrt(RADIUS**2 - LEAD / np.pi * PITCH * (hinge - 0.5))
    bend = 2 * np.arcsin(PITCH / (2 * radius))
    amount = np.interp(ticks, [65, 185, 249, 369, 405], released)
    return np.pad(bend * np.clip(hinge - amount[:, None], 0, 1), ((0, 0), (1, 0)))


def reference():
    phases = (
        ["Align"] * 65
        + ["Push 1"] * 120
        + ["Lift"] * 10
        + ["Mid hold"] * 38
        + ["Advance"] * 16
        + ["Push 2"] * 120
        + ["Raise"] * 36
        + ["Withdraw"] * 40
        + ["Settle"] * 120
    )
    n = len(phases) * SUBSTEPS
    t = np.arange(n) / SUBSTEPS
    angles = unwind(t, [0, 18, 18, 32, 40])
    poses = chain(angles)
    velocities = np.zeros((n, len(BODIES), 6))
    velocities[1:, :, :3] = np.diff(poses[..., :3], axis=0) * HZ
    velocities[1:, :, 3] = np.diff(np.cumsum(np.pad(angles, ((0, 0), (1, 0))), 1), axis=0) * HZ
    names = sorted(reporting_names())
    links = np.zeros((n, len(names), 7))
    links[:, :, 6] = 1
    links[:, :, 2] = 1.1
    commands = np.zeros((len(phases), 2, 28))
    stroke = np.interp(t, [65, 185, 195, 233, 249, 369, 405, 445], [0, 1, 0.7, 0.7, 1, 2, 1, 0])
    commands[:, :, 0] = stroke[::SUBSTEPS, None] * 0.45
    for side in SIDES:
        hand = links[:, names.index(side + "_hand_base_link")]
        hand[:, 1] = 0.1 + 0.2 * stroke
        hand[:, 3:] = Rotation.from_matrix([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).as_quat()

    # Numeric contact actor order is all reporting links, slats, then the desk.
    rows = []
    first = len(names)
    desk = first + len(BODIES)
    for j in range(n):
        label = phases[j // SUBSTEPS]
        if j % SUBSTEPS == 0 and t[j] < 65:
            rows.append((j + 1, first + 20, first, 0, 0.3, 0.01, *ORIGIN, 0))
        for k in range(2 + int(np.count_nonzero(angles[j, 1:] == 0))):
            rows.append((j + 1, first + k, desk, 0, MASS * 9.81, 0.01, *ORIGIN, 0))
        if label not in ("Push 1", "Push 2"):
            continue
        slat = poses[j, :, 2].argmax()
        for sign, side in zip((-1, 1), SIDES):
            for k, finger in enumerate(DIGITS[2:]):
                idx = names.index(f"{side}_{finger}_DIP_Link")
                point = poses[j, slat, :3] + [sign * (0.09 + k * 0.02), 0, 0]
                links[j, idx, :3] = point + [0, 0, 0.015]
                rows.append((j + 1, idx, first + slat, 1, 0.2, 1.0, *point, -0.5))
    return {
        "poses": poses,
        "angles": angles,
        "velocities": velocities,
        "links": links,
        "names": names,
        "contacts": np.asarray(rows),
        "phases": phases,
        "steps": n,
        "commands": commands,
        "masses": np.full(len(BODIES), MASS),
        "materials": np.tile(BAMBOO, (len(BODIES), 1)),
    }


def readings(result):
    ticks = np.arange(1, result["ticks"] + 1)
    n = len(ticks)
    steps = ticks * SUBSTEPS
    depth = np.zeros((n, 2, 5))
    for name in ("push1_steps", "push2_steps"):
        start, end = result[name]
        depth[(steps >= start) & (steps <= end), :, 2:] = 1.2
    pressure = np.zeros((n, 2, 451))
    pressure[:, :, :5] = depth * 0.4
    objects = ["/World/Objects/" + name for name in BODIES]
    return {
        "result": result,
        "ticks": ticks,
        "steps": steps,
        "sensor_ticks": np.stack((ticks, ticks), axis=1),
        "targets": np.broadcast_to(objects, (n, 2, len(BODIES))).copy(),
        "regions": np.tile([d + "_tip" for d in DIGITS] + ["palm"] * 446, (2, 1)),
        "depth_mm": depth,
        "marker_mm": depth * 0.3,
        "pressure": pressure,
        "matrix_error": np.zeros(n),
        "surface_error_mm": np.zeros(n),
        "scale_mm": np.array([0, 4]),
    }


class Spreading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.good = reference()

    def test_real_roll_shape_and_three_pad_push(self):
        r = verify(**self.good)
        self.assertGreater(r["initial_curl_deg"], 720)
        self.assertEqual(r["settled"]["slats"], 42)
        self.assertEqual(r["robot_links_reporting"], 66)
        self.assertAlmostEqual(r["settled"]["length_min_mm"], len(BODIES) * PITCH - GAP)
        self.assertEqual(r["hold_s"], 2)
        self.assertEqual(r["mid_flat_slats"], 20)
        self.assertGreaterEqual(r["mid_raised_slats_min"], 15)
        self.assertGreaterEqual(r["mid_curl_min_deg"], 240)
        for label in ("push1", "push2"):
            self.assertEqual(r[label]["fingers"], [list(DIGITS[2:])] * 2)
            self.assertGreaterEqual(r["progress"][label]["loaded_landings"], 6)
            self.assertGreaterEqual(r["progress"][label]["curl_drop_deg"], 240)

    def test_first_push_opens_everything_second_push_in_air(self):
        t = np.arange(self.good["steps"]) / SUBSTEPS
        q = unwind(t, [0, 40, 40, 40, 40])
        c = self.good["contacts"]
        empty = (c[:, 0] > 249 * SUBSTEPS) & (c[:, 3] == 1)
        with self.assertRaisesRegex(RuntimeError, "half-unrolled"):
            verify(**dict(self.good, poses=chain(q), angles=q, contacts=c[~empty]))

    def test_unroll_after_lift_or_before_second_push(self):
        t = np.arange(self.good["steps"]) / SUBSTEPS
        for released, message in [
            ([0, 18, 18, 20, 40], "under load during push2"),
            ([0, 30, 30, 37, 40], "half-unrolled"),
            ([0, 18, 29, 35, 40], "half-unrolled"),
        ]:
            q = unwind(t, released)
            with self.subTest(released=released), self.assertRaisesRegex(RuntimeError, message):
                verify(**dict(self.good, poses=chain(q), angles=q))

    def test_correct_flat_count_but_missing_residual_roll(self):
        # Keep the same 20-strip footprint. A broad arch lacks winding, and a
        # low shelf followed by a tight curl has too few airborne strips.
        t = np.arange(self.good["steps"]) / SUBSTEPS
        w = np.interp(t, [120, 185, 249, 318], [0, 1, 1, 0])[:, None]
        for residual, message in [
            ([10] * 22, "residual curl"),
            ([8, -2, -2, -2, -2, 0, 0, 0] + [19.5] * 14, "suspended strips"),
        ]:
            target = np.deg2rad([0] * 19 + residual)
            q = self.good["angles"] * (1 - w) + target * w
            with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                verify(**dict(self.good, poses=chain(q), angles=q))

    def test_missing_second_push_load_with_ideal_landings(self):
        c = self.good["contacts"].copy()
        second = (c[:, 0] > 249 * SUBSTEPS) & (c[:, 3] == 1)
        c[second, 4] = 0
        with self.assertRaisesRegex(RuntimeError, "bilateral.*push2"):
            verify(**dict(self.good, contacts=c))
        with self.assertRaisesRegex(RuntimeError, "bilateral.*push2"):
            verify(**dict(self.good, contacts=c[~second]))

    def test_hands_must_clear_roll(self):
        links = self.good["links"].copy()
        links[211 * SUBSTEPS, self.good["names"].index("left_middle_DIP_Link"), 2] = ORIGIN[2]
        with self.assertRaisesRegex(RuntimeError, "lift clear"):
            verify(**dict(self.good, links=links))
        c = self.good["contacts"].copy()
        c[211 * SUBSTEPS == c[:, 0], 1:3] = [1, 66]
        with self.assertRaisesRegex(RuntimeError, "during release"):
            verify(**dict(self.good, contacts=c))

    def test_starts_flat_or_whole_roll_slides(self):
        for rolled in (False, True):
            with self.subTest(rolled=rolled):
                q = np.tile(self.good["angles"][0 if rolled else -1], (self.good["steps"], 1))
                poses = chain(q)
                if rolled:
                    poses[:, :, 1] += np.linspace(0, 0.19, len(q))[:, None]
                with self.assertRaisesRegex(RuntimeError, "slid|initial coil"):
                    verify(**dict(self.good, poses=poses, angles=q))

    def test_only_middle_flat_or_last_two_overlap(self):
        p = (self.good["poses"][-1:, :, :3] - ORIGIN) * 1000
        r = np.tile(np.eye(3), (1, len(BODIES), 1, 1))
        q = np.zeros((1, len(BODIES) - 1))
        check_flat(p, r, q)
        for change in ("edges", "overlap", "sideways", "backwards"):
            xyz = p.copy()
            if change == "edges":
                xyz[0, [0, -1], 2] += 1
            elif change == "overlap":
                # Total length is unchanged. Two interior strips share a footprint.
                xyz[0, 14] = xyz[0, 13]
            elif change == "sideways":
                xyz[0, -1, 0] += 5
            else:
                xyz[0, :, 1] *= -1
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                check_flat(xyz, r, q)

    def test_recoil_even_if_final_image_is_flat(self):
        q = self.good["angles"].copy()
        q[-520:-480, -1] = np.deg2rad(np.r_[np.linspace(0, 9, 20), np.linspace(9, 0, 20)])
        with self.assertRaisesRegex(RuntimeError, "curled back"):
            verify(**dict(self.good, poses=chain(q), angles=q))

    def test_two_second_minimum_and_release(self):
        phases = self.good["phases"].copy()
        phases[-120] = "Withdraw"
        with self.assertRaisesRegex(RuntimeError, "Short"):
            verify(**dict(self.good, phases=phases))
        c = self.good["contacts"].copy()
        c[c[:, 0] == 411 * SUBSTEPS, 1:3] = [1, 66]
        with self.assertRaisesRegex(RuntimeError, "during release"):
            verify(**dict(self.good, contacts=c))
        links = self.good["links"].copy()
        links[-1, self.good["names"].index("right_ring_DIP_Link"), 2] = ORIGIN[2] + 0.03
        with self.assertRaisesRegex(RuntimeError, "withdraw"):
            verify(**dict(self.good, links=links))

    def test_no_one_handed_or_two_finger_pass(self):
        c = self.good["contacts"]
        for ids in (DIGITS[2:], ("middle",)):
            missing = [self.good["names"].index(f"left_{d}_DIP_Link") for d in ids]
            with self.subTest(missing=ids), self.assertRaisesRegex(RuntimeError, "bilateral"):
                verify(**dict(self.good, contacts=c[~np.isin(c[:, 1], missing)]))
        reverse = c.copy()
        reverse[:, 9] *= -1
        with self.assertRaisesRegex(RuntimeError, "forward"):
            verify(**dict(self.good, contacts=reverse))

    def test_lost_contact_evidence(self):
        c = self.good["contacts"]
        for bad in (c[c[:, 0] != 653], c[c[:, 2] != 66], c[c[:, 1] != 89]):
            with self.assertRaises(RuntimeError):
                verify(**dict(self.good, contacts=bad))
        with self.assertRaises(RuntimeError):
            verify(**dict(self.good, names=self.good["names"][:-1]))

    def test_actual_arms_and_wrists(self):
        for name in ("Link4_L", "left_hand_base_link", "right_hand_base_link"):
            links = self.good["links"].copy()
            joint = links[721, self.good["names"].index(name)]
            if name == "Link4_L":
                joint[2] = SHOULDER_M + 1e-4
            elif name.startswith("left"):
                joint[3:] = Rotation.from_euler("y", -90, degrees=True).as_quat()
            else:
                joint[3:] = Rotation.from_matrix([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]).as_quat()
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                verify(**dict(self.good, links=links))

    def test_single_rigid_overlap_or_robot_collision(self):
        for kind in ("rigid", "arm", "desk"):
            c = self.good["contacts"].copy()
            if kind == "rigid":
                c[0, 5] = RIGID_MM + 1e-5
            else:
                c[0, 1:3] = [3, 11 if kind == "arm" else 66 + len(BODIES)]
            with self.subTest(kind=kind), self.assertRaisesRegex(RuntimeError, "Rigid|self|table"):
                verify(**dict(self.good, contacts=c))


class TouchEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = readings(verify(**reference()))

    def test_matching_fingers(self):
        mt = verify_mt(**self.reference)
        self.assertEqual(mt["lag_ticks"], 0)
        for side in SIDES:
            for label in ("push1", "push2"):
                self.assertEqual(mt[label][side]["min_fingers"], 3)

    def test_single_frame_faults(self):
        for field, idx, value in [
            ("sensor_ticks", (115, 0), 115),
            ("steps", 115, 115 * SUBSTEPS),
            ("depth_mm", (115, 1, 2), 0.15),
            ("pressure", (115, 0, 4), 0),
            ("pressure", (-1, 1, 4), 0.01),
            ("depth_mm", (255, 1, 3), 0),
            ("sensor_ticks", (281, 1), 281),
            ("pressure", (320, 1, 2), 0),
            ("pressure", (210, 0, 2), 0.3),
            ("marker_mm", (310, 0, 3), 0),
            ("marker_mm", (207, 1, 4), 0.1),
            ("matrix_error", 190, 0.001),
            ("surface_error_mm", 80, 0.01),
            ("targets", (71, 1, 8), "/World/Objects/slat_01"),
            ("scale_mm", 1, 3),
        ]:
            bad = self.reference[field].copy()
            bad[idx] = value
            with self.subTest(field=field, idx=idx), self.assertRaises(RuntimeError):
                verify_mt(**{**self.reference, field: bad})

    def test_shifted_depth_with_unchanged_timestamps(self):
        for key in ("push1_steps", "push2_steps"):
            start = (self.reference["result"][key][0] - 1) // SUBSTEPS
            bad = self.reference["depth_mm"].copy()
            bad[start - 1] = bad[start]
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "onset mismatch"):
                verify_mt(**dict(self.reference, depth_mm=bad))

    def test_different_pressure_and_depth_fingers(self):
        pressure = self.reference["pressure"].copy()
        pressure[:, :, :5] = pressure[:, :, :5][:, :, ::-1]
        with self.assertRaisesRegex(RuntimeError, "three-finger"):
            verify_mt(**dict(self.reference, pressure=pressure))


class PackagedMat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Usd.Stage.Open(str(MODELS / f"{TASK}_physics.usdc"))
        cls.display = Usd.Stage.Open(str(MODELS.parent / "scenes" / f"{TASK}.usda"))

    def test_native_scene_and_tactile_targets(self):
        self.assertIs(TASKS[TASK], UnrollBambooMat)
        self.assertEqual(PAIRS[UnrollBambooMat.target], (BODIES, BODIES))
        self.assertEqual(len(BODIES), 42)
        self.assertEqual(
            tuple(self.display.GetPrimAtPath("/World/Objects").GetChildrenNames()), BODIES
        )
        for shot in ("Overview", "Profile", "Push1", "MidHold", "Push2", "Final"):
            self.assertTrue(self.display.GetPrimAtPath("/World/" + shot).IsA(UsdGeom.Camera))
        atlas = self.display.GetPrimAtPath("/World/Looks/WovenBamboo/Atlas")
        self.assertTrue(atlas.GetAttribute("inputs:file").Get().resolvedPath)
        friction = self.stage.GetPrimAtPath("/Bamboo")
        surface = self.stage.GetPrimAtPath("/Table/Surface")
        self.assertEqual(
            surface.GetAttribute("physxMaterial:frictionCombineMode").Get(), "multiply"
        )
        for key, v in zip(("staticFriction", "dynamicFriction", "restitution"), BAMBOO):
            self.assertAlmostEqual(friction.GetAttribute("physics:" + key).Get(), v)
        for name in ("staticFriction", "dynamicFriction"):
            self.assertEqual(surface.GetAttribute("physics:" + name).Get(), 1.0)

    def test_exact_dynamic_geometry(self):
        colliders = {
            str(p.GetPath())
            for p in self.stage.Traverse()
            if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetParent().GetPath() != "/Table"
        }
        self.assertEqual(colliders, {"/Objects/" + n + "/bamboo" for n in BODIES})
        cache = UsdGeom.XformCache()
        for name in BODIES:
            path = "/Objects/" + name
            body = self.stage.GetPrimAtPath(path)
            drawing = self.display.GetPrimAtPath("/World" + path)
            self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertTrue(body.GetAttribute("physics:rigidBodyEnabled").Get())
            self.assertIs(body.GetAttribute("physics:kinematicEnabled").Get(), False)
            self.assertIs(body.GetAttribute("physxRigidBody:disableGravity").Get(), False)
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0.0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0.0)
            self.assertAlmostEqual(body.GetAttribute("physics:mass").Get(), MASS)
            mesh, visible = (p.GetChild("bamboo") for p in (body, drawing))
            for key in ("points", "faceVertexCounts", "faceVertexIndices"):
                np.testing.assert_array_equal(
                    mesh.GetAttribute(key).Get(), visible.GetAttribute(key).Get()
                )
            points = np.array(mesh.GetAttribute("points").Get())
            # USD stores the rigid pose as a float quaternion and the Viewer
            # pose as a double matrix. Compare all vertices in world metres.
            world = np.column_stack([points, np.ones(len(points))])
            np.testing.assert_allclose(
                world @ np.asarray(cache.GetLocalToWorldTransform(mesh)),
                world @ np.asarray(cache.GetLocalToWorldTransform(visible)),
                rtol=0,
                atol=1e-8,
            )
            np.testing.assert_allclose(np.ptp(points, axis=0) * 1000, [SPAN, PITCH - GAP, THICK])
            self.assertEqual(mesh.GetAttribute("physics:approximation").Get(), "convexHull")
            self.assertAlmostEqual(mesh.GetAttribute("physxCollision:contactOffset").Get(), 0.00025)
            self.assertEqual(mesh.GetAttribute("physxCollision:restOffset").Get(), 0.0)
            self.assertEqual(
                mesh.GetRelationship("material:binding:physics").GetTargets(), ["/Bamboo"]
            )
            self.assertEqual(
                len(visible.GetAttribute("primvars:st").Get()),
                len(visible.GetAttribute("faceVertexIndices").Get()),
            )

    def test_only_passive_revolutes_between_adjacent_strips(self):
        root = self.stage.GetPrimAtPath("/Objects/" + BODIES[0])
        self.assertTrue(root.HasAPI(UsdPhysics.ArticulationRootAPI))
        self.assertTrue(root.GetAttribute("physxArticulation:enabledSelfCollisions").Get())
        self.assertEqual(root.GetAttribute("physxArticulation:sleepThreshold").Get(), 0)
        joints = [p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Joint)]
        self.assertEqual(len(joints), len(BODIES) - 1)
        for i, joint in enumerate(joints):
            self.assertTrue(joint.IsA(UsdPhysics.RevoluteJoint))
            self.assertEqual(joint.GetAttribute("physics:axis").Get(), "X")
            for k in (0, 1):
                ref = joint.GetRelationship(f"physics:body{k}").GetTargets()
                self.assertEqual(ref, ["/Objects/" + BODIES[i + k]])
                pin = joint.GetAttribute(f"physics:localPos{k}").Get()
                np.testing.assert_allclose(pin, [0, (1 - 2 * k) * PITCH / 2000, PIN / 1000])
            self.assertEqual(joint.GetAttribute("physics:lowerLimit").Get(), -2.0)
            self.assertAlmostEqual(joint.GetAttribute("physics:upperLimit").Get(), LIMIT, places=5)
            for key, value in (
                ("stiffness", STIFFNESS),
                ("damping", DAMPING),
                ("targetPosition", 0),
                ("targetVelocity", 0),
            ):
                attr = joint.GetAttribute("drive:angular:physics:" + key)
                self.assertFalse(attr.GetNumTimeSamples())
                self.assertAlmostEqual(attr.Get(), np.deg2rad(value), places=10)
