"""Independent spatial, tactile and Public asset guards for Tie Cow Hitch."""

import unittest
from types import SimpleNamespace

import numpy as np
from pxr import Usd
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS
from revobench.tabletop.tie_cow_hitch import check_capsule, check_stage, plan
from revobench.tabletop.tie_cow_hitch_geometry import (
    BAR_HALF,
    BAR_RADIUS,
    HALF,
    N,
    PITCH,
    RADIUS,
    axes,
    centreline,
    check_geometry,
    check_lock,
    check_threading,
    segment_distance,
)
from revobench.tabletop.verify_tie_cow_hitch import (
    BODIES,
    GRASPS,
    HZ,
    LABELS,
    MODELS,
    TASK,
    TUG_STEPS,
    check_feed,
    check_grasps,
    check_robot,
    check_tactile,
    expected_links,
    force_channels,
    friction_lock,
    tug_forces,
    tug_response,
    verify_mt,
    verify_tug,
)


# Topology-only fixture. Each half is oriented tip-to-bight for construction.
# The two tips traverse the membrane five samples apart. No stored poses
# or simulator output are used as a substitute for the test.
def loop(n=160):
    halves = []
    for k, s in enumerate([-1, 1]):
        arm = np.zeros((n, HALF + 1, 3))
        arm[:, 0, 0] = s * 0.011
        arm[:, 0, 1] = np.linspace(-0.050, 0.075, n) - k * 0.004
        arm[:, 0, 2] = np.linspace(-0.090, -0.17, n)
        arm[:, 13:18] = np.array(
            [
                [0.02, -0.024, -0.016],
                [0.029, -0.022, 0.006],
                [0.031, -0.013, 0.021],
                [0.033, 0.009, 0.023],
                [0.034, 0.025, 0.008],
            ]
        ) * [s, 1, 1]
        arm[:, 1:13] = np.linspace(arm[:, 0], arm[:, 13], 14, axis=1)[:, 1:-1]
        arm[:, 18:HALF] = np.linspace(
            arm[:, 17], [s * 0.034, 0.025, -0.142], HALF - 17, axis=1
        )[:, 1:]
        arm[:, HALF] = [0, 0.025, -0.155]
        halves.append(arm)
    return np.concatenate((halves[0], halves[1][:, -2::-1]), axis=1)


def physics():
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths = [
        str(MODELS / f"{name}_physics.usdc") for name in ("tabletop_revotron", TASK)
    ]
    return stage


def drape():
    stage = physics()
    poses = []
    for name in BODIES:
        body = stage.GetPrimAtPath("/Objects/" + name)
        q = body.GetAttribute("xformOp:orient").Get()
        poses.append(
            [*body.GetAttribute("xformOp:translate").Get(), *q.GetImaginary(), q.GetReal()]
        )
    return axes(np.stack([poses] * 3))


class CowHitchAssets(unittest.TestCase):
    def test_public_scene_and_all_mt_targets(self):
        controller = TASKS[TASK]
        self.assertEqual(PAIRS[controller.target], (BODIES, BODIES))
        self.assertEqual(len(BODIES), 60)
        self.assertEqual(len(expected_links()), 66)
        stage = Usd.Stage.Open(str(MODELS.parent / "scenes" / (TASK + ".usda")))
        for camera in ("Overview", "Profile", "Thread", "Knot", "Finish"):
            self.assertEqual(stage.GetPrimAtPath("/World/" + camera).GetTypeName(), "Camera")
        for name in BODIES:
            p = stage.GetPrimAtPath("/World/Objects/" + name)
            self.assertTrue(p.GetAttribute("xformOp:transform"))
            self.assertTrue(any(i.GetTypeName() == "Mesh" for i in Usd.PrimRange(p)))

    def test_passive_joints_and_contacts(self):
        stage = physics()
        check_stage(stage)
        for path, attr, value in [
            ("/Physics", "physics:gravityMagnitude", 0.0),
            ("/Physics", "physxScene:timeStepsPerSecond", 240),
            ("/Objects/cord_13", "physics:kinematicEnabled", True),
            ("/Objects/cord_17", "physxContactReport:threshold", 1.0),
            ("/Objects/cord_00/strand_1", "physics:collisionEnabled", False),
            ("/Objects/cord_00/strand_0", "radius", 0.007),
            ("/Objects/cord_59", "physxRigidBody:disableGravity", True),
            ("/Objects/cord_23", "physxRigidBody:sleepThreshold", 0.001),
            ("/Objects/cord_18/strand_2", "physxCollision:contactOffset", 0.0005),
            ("/Pivots/pivot_30", "drive:rotX:physics:targetPosition", 30.0),
            ("/Pivots/pivot_04", "limit:transZ:physics:low", -1.0),
            ("/Bar/rod", "physxCollision:restOffset", -0.001),
            ("/Bar/AftTenon", "physics:collisionEnabled", False),
            ("/Objects/cord_22", "physxRigidBody:linearDamping", 7.0),
            ("/Objects/cord_11", "physics:mass", 0.5),
            ("/Pivots/pivot_12", "drive:rotX:physics:type", "acceleration"),
        ]:
            with self.subTest(path=path, attr=attr):
                a = stage.GetPrimAtPath(path).GetAttribute(attr)
                a.Set(value)
                with self.assertRaises(RuntimeError):
                    check_stage(stage)
                a.Clear()

    def test_capsules_and_braid_share_the_same_surface(self):
        self.assertAlmostEqual(2 * RADIUS, 0.010)
        self.assertTrue(0.72 <= N * PITCH <= 0.76)
        stage = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
        stage.SetEditTarget(stage.GetSessionLayer())
        check_capsule(stage.GetPrimAtPath("/World/Stand/Rail"), 2 * BAR_HALF, BAR_RADIUS)
        for name in BODIES:
            braid = stage.GetPrimAtPath(f"/World/Objects/{name}/Braid")
            check_capsule(braid, PITCH, RADIUS)
        attr = braid.GetAttribute("points")
        points = attr.Get()
        points[10] *= 0.97
        attr.Set(points)
        with self.assertRaisesRegex(RuntimeError, "Visual surface"):
            check_capsule(braid, PITCH, RADIUS)

    def test_stand_rejects_an_invisible_collision_surface(self):
        stage = physics()
        part = stage.GetPrimAtPath("/Bar/AftTenon")
        attr = part.GetAttribute("points")
        points = attr.Get()
        points[1] *= 0.98
        attr.Set(points)
        with self.assertRaisesRegex(RuntimeError, "stand surface"):
            check_stage(stage)

    def test_commands_have_no_object_targets(self):
        stage = Usd.Stage.Open(str(MODELS / f"{TASK}_motion.usdc"))
        clip = stage.GetDefaultPrim()
        q = np.asarray(clip.GetAttribute("jointTargetsRad").Get()).reshape(-1, 2, 28)
        bounds = np.broadcast_to([-np.pi * 2, np.pi * 2], (2, 28, 2))
        commands = plan(SimpleNamespace(bounds=bounds, home=q[0]))
        self.assertEqual(len(commands), LABELS[-1][0])
        np.testing.assert_array_equal(np.asarray([v for _, v in commands]), q)
        self.assertFalse(clip.GetChildren())
        self.assertEqual(
            {a.GetName() for a in clip.GetAuthoredAttributes()}, {"jointTargetsRad", "tickHz"}
        )


class CowHitchGeometry(unittest.TestCase):
    def test_draping_alone_fails(self):
        a, b = drape()
        self.assertEqual(check_geometry(a, b)["max_self_overlap_mm"], 0)
        with self.assertRaisesRegex(RuntimeError, "exactly once"):
            check_threading(centreline(a, b), 2)

    def test_signed_double_threading(self):
        result = check_threading(loop(), 150)
        self.assertEqual(result["crossing_steps"], [97, 102])
        self.assertGreater(result["final_signed_turns"][0], 0.88)
        self.assertLess(result["final_signed_turns"][1], -0.88)
        self.assertGreater(min(result["min_tail_through_mm"]), 56.0)

    def test_tip_and_bight_must_both_travel(self):
        p = np.zeros((329 * 8, N + 1, 3))
        p[246 * 8 - 1, [0, -1], 1] = -0.035
        p[-1, [0, -1], 1] = 0.032
        p[-1, HALF] = [0, -0.03, -0.10]
        np.testing.assert_allclose(check_feed(p), [67.0, 67.0])
        p[-1, HALF, 1] = 0
        with self.assertRaisesRegex(RuntimeError, "coordinated"):
            check_feed(p)
        p[-1, HALF, 1] = -0.03
        p[-1, -1, 1] = -0.012
        with self.assertRaisesRegex(RuntimeError, "coordinated"):
            check_feed(p)

    def test_projected_crossing_and_single_tail(self):
        p = loop()
        # Keep the complete YZ projection. One end now passes outside the rim.
        p[:, :9, 0] -= 0.12
        with self.assertRaisesRegex(RuntimeError, "exactly once"):
            check_threading(p, 150)
        p = loop()
        p[:, -10:] = p[0, -10:]
        with self.assertRaisesRegex(RuntimeError, "exactly once"):
            check_threading(p, 150)

    def test_rethreading_and_teleport_are_rejected(self):
        p = loop()
        with self.assertRaisesRegex(RuntimeError, "exactly once"):
            check_threading(np.concatenate((p, p[::-1], p)), 470)
        with self.assertRaisesRegex(RuntimeError, "skipped"):
            check_threading(p[[0, 152, 155, 159]], 2)
        p[130:, 14:18, 2] = -0.01
        with self.assertRaisesRegex(RuntimeError, "draped"):
            check_threading(p, 150)

    def test_geometric_penetration_and_joint_mismatch(self):
        a, b = drape()
        a[1, 12, 2] += 0.001
        b[1, 12, 2] += 0.001
        with self.assertRaisesRegex(RuntimeError, "Separated"):
            check_geometry(a, b)
        a, b = drape()
        with self.assertRaisesRegex(RuntimeError, "penetrated the bar"):
            check_geometry(a - [0, 0, 0.008], b - [0, 0, 0.008])
        # A closed circle has valid local joints and two overlapping free ends.
        angle = np.linspace(0, 2 * np.pi, N + 1)
        radius = PITCH / (2 * np.sin(np.pi / N))
        ring = np.stack(
            [radius * np.cos(angle), radius * np.sin(angle), np.full_like(angle, -0.16)], axis=1
        )
        ring = np.stack([ring, ring])
        with self.assertRaisesRegex(RuntimeError, "Non-adjacent"):
            check_geometry(ring[:, :-1], ring[:, 1:])

    def test_sweep_cannot_skip_collision(self):
        a, b = drape()
        a[1:, :, 0] += 0.01
        b[1:, :, 0] += 0.01
        with self.assertRaisesRegex(RuntimeError, "inter-step"):
            check_geometry(a, b)

    def test_finite_segments_including_parallel_and_crossed(self):
        a = np.array([[0.0, 0.0, 0.0]] * 3)
        b = a + [1, 0, 0]
        c = np.array([[0.2, 0.5, 0], [0.3, 1, 0], [2, 0, 0]])
        d = np.array([[0.7, 0.5, 0], [0.3, -1, 0], [3, 0, 0]])
        np.testing.assert_allclose(segment_distance(a, b, c, d), [0.5, 0, 1])

    def test_unloaded_radius_and_drift(self):
        p = loop()
        p[91:, HALF] = [0.0, -0.015, -0.037]
        p[91:] = p[-1]
        self.assertLess(check_lock(p, 91, 30)["final_bight_mm"], 44)
        p[130, HALF, 2] = -0.06
        with self.assertRaisesRegex(RuntimeError, "seated"):
            check_lock(p, 91, 30)
        p[130, HALF, 2] = -0.037
        p[145, 0, 0] += 0.01
        with self.assertRaisesRegex(RuntimeError, "still moving"):
            check_lock(p, 91, 30)

    def test_disappearing_clamp_or_loss_of_rod_support(self):
        bar = np.ones(100)
        clamps = np.ones((100, 2))
        self.assertEqual(friction_lock(bar, clamps, 10)["clamped_fraction"], [1.0, 1.0])
        clamps[-5:, 1] = 0
        with self.assertRaisesRegex(RuntimeError, "friction"):
            friction_lock(bar, clamps, 10)
        clamps[:] = 1
        bar[-1] = 0
        with self.assertRaisesRegex(RuntimeError, "friction"):
            friction_lock(bar, clamps, 10)


class CowHitchSupport(unittest.TestCase):
    def test_pull_profile_on_both_free_ends_only(self):
        for bias in (-0.055, 0.0, 0.055):
            loads = tug_forces(bias)
            self.assertEqual(loads.shape, (7 * HZ, N, 3))
            self.assertFalse(loads[:, 1:-1].any() or loads[:, :, :2].any())
            self.assertFalse(loads[: HZ // 2].any() or loads[2 * HZ - 1 :].any())
            self.assertTrue((loads[:, :, 2] <= 0).all())
            np.testing.assert_allclose(-loads[HZ, [0, -1], 2], [0.18 + bias, 0.18 - bias])
            np.testing.assert_allclose(-loads[360:840, :, 2].sum(axis=1), 0.36)
        with self.assertRaisesRegex(RuntimeError, "Unknown load"):
            tug_forces(0.18)
        with self.assertRaisesRegex(RuntimeError, "Wrong tug"):
            verify_tug({}, {"external_N": np.zeros_like(loads)})
        loads[:, HALF] = loads[:, 0]
        with self.assertRaisesRegex(RuntimeError, "Wrong tug"):
            verify_tug({}, {"external_N": loads}, bias)

    def test_pull_requires_response_on_each_side_and_recoil(self):
        bar = np.ones(TUG_STEPS)
        clamps = np.full((TUG_STEPS, 2), 0.1)
        z = np.full_like(clamps, -0.18)
        full = slice(360, 840)
        bar[full] = 1.5
        clamps[full] = 0.17
        z[full] -= 0.001
        result = tug_response(bar, clamps, z)
        self.assertEqual(result["minimum_clamp_fraction_under_full_pull"], 1.0)
        self.assertEqual(result["mean_normal_N"]["full_load"]["bar"], 1.5)
        for side in (0, 1):
            frozen = z.copy()
            frozen[:, side] = -0.18
            with self.assertRaisesRegex(RuntimeError, "travel or recoil"):
                tug_response(bar, clamps, frozen)
            stuck = z.copy()
            stuck[840:, side] = z[400, side]
            with self.assertRaisesRegex(RuntimeError, "travel or recoil"):
                tug_response(bar, clamps, stuck)
            static = clamps.copy()
            static[:, side] = 0.1
            with self.assertRaisesRegex(RuntimeError, "contact response"):
                tug_response(bar, static, z)
            static[full, side] = 0
            with self.assertRaisesRegex(RuntimeError, "Unloaded strand"):
                tug_response(bar, static, z)
        with self.assertRaisesRegex(RuntimeError, "contact response"):
            tug_response(np.ones_like(bar), clamps, z)

    def test_pull_requires_continuation_from_same_knot(self):
        trace = {"rope_poses": np.ones((1, N, 7))}
        tug = {
            "external_N": tug_forces(),
            "steps": np.arange(1, TUG_STEPS + 1),
            "before": np.zeros((N, 7)),
        }
        with self.assertRaisesRegex(RuntimeError, "reset"):
            verify_tug(trace, tug)
        tug["steps"] = tug["steps"][1:]
        with self.assertRaisesRegex(RuntimeError, "Truncated"):
            verify_tug(trace, tug)

    def test_real_pair_channels_separate_bight_and_tails(self):
        names = (*BODIES, *sorted(expected_links()), "bar", "desk")
        finger = names.index("left_index_DIP_Link")
        rows = np.array(
            [
                [1, 0, finger, 1, 1, 8, 0, 0, 8],
                [2, HALF + 1, finger, 1, 1, 16, 0, 0, 16],
                [3, N - 2, finger, 1, 1, 24, 0, 0, 24],
                [4, N - 1, finger, 0, 0.1, 1, 0, 0, 1],
                [5, 12, HALF - 2, 0, 0.1, 0.23, 0, 0, 0],
                [6, HALF + 1, N - 13, 0, 0.1, 0.18, 0, 0, 0],
            ],
            float,
        )
        depths, loads, _, clamps, off = force_channels(rows, names, 8)
        np.testing.assert_allclose(loads[0, 0, 1, [0, HALF + 1, N - 2]], [1, 2, 3])
        np.testing.assert_allclose(clamps[4:6], [[0.23, 0], [0, 0.18]])
        self.assertEqual(off, 4)
        self.assertEqual(depths[BODIES[-1], names[finger], "rigid"], 0.1)
        rows[-1, 1:3] = [HALF, HALF + 1]
        with self.assertRaisesRegex(RuntimeError, "neighbour"):
            force_channels(rows, names, 8)

    def test_release_excludes_hidden_rigid_assistance(self):
        names = (*BODIES, *sorted(expected_links()), "bar", "desk")
        finger = names.index("left_thumb_DIP_Link")
        rows = np.array([[500 * 8, HALF - 1, finger, 0, 0.1, 0.2, 0, 0, 0.2]], float)
        with self.assertRaisesRegex(RuntimeError, "Unexpected hand support"):
            force_channels(rows, names, LABELS[-1][0] * 8)
        rows[0, 0] += 0.5
        with self.assertRaisesRegex(RuntimeError, "malformed"):
            force_channels(rows, names, LABELS[-1][0] * 8)

    def test_both_transfers_need_three_pads_and_two_tails(self):
        loads = np.zeros((LABELS[-1][0], 2, 5, N))
        for j, (side, first, last) in enumerate(GRASPS):
            pads = loads[first - 1 : last, side]
            if j == 0:
                pads[:, :3, HALF] = 0.1
            elif j == 4:
                pads[:, 0, HALF - 2] = 0.1
                pads[:, 1:3, HALF + 2] = 0.1
            else:
                pads[:, 0, 0] = 0.1
                pads[:, 1:3, -1] = 0.1
        crossings = [2363, 2374]
        self.assertGreater(min(check_grasps(loads, crossings)), 0.29)
        with self.assertRaisesRegex(RuntimeError, "outside"):
            check_grasps(loads, [1600, 2374])
        copy = loads.copy()
        copy[285, 0, 2, HALF] = 0
        with self.assertRaisesRegex(RuntimeError, "three-finger"):
            check_grasps(copy, crossings)
        copy = loads.copy()
        copy[643, 0, :, -1] = 0
        with self.assertRaisesRegex(RuntimeError, "Both rope tails"):
            check_grasps(copy, crossings)
        copy = loads.copy()
        copy[1650, 0, 0, HALF - 2] = 0
        copy[1650, 0, 0, HALF + 3] = 0.1
        with self.assertRaisesRegex(RuntimeError, "Both sides"):
            check_grasps(copy, crossings)
        loads[855, 1, 1, 2] = 1
        with self.assertRaisesRegex(RuntimeError, "handed over"):
            check_grasps(loads, crossings)

    def test_mt_pressure_depth_and_alignment(self):
        ticks = np.arange(1, LABELS[-1][0] + 1)
        depth = np.zeros((len(ticks), 2, 5))
        depth[:-120, :, :3] = 0.5
        pressure = depth.copy()
        self.assertEqual(len(check_tactile(ticks, depth, pressure)), len(GRASPS))
        with self.assertRaisesRegex(RuntimeError, "shifted"):
            check_tactile(ticks + 1, depth, pressure)
        for readings in (depth, pressure):
            for side, first, last in GRASPS:
                sample = (first + last) // 2 - 1, side, 2
                readings[sample] = 0
                with self.assertRaisesRegex(RuntimeError, "three loaded"):
                    check_tactile(ticks, depth, pressure)
                readings[sample] = 0.5
        with self.assertRaisesRegex(RuntimeError, "shifted"):
            check_tactile(ticks[:-1], depth[:-1], pressure[:-1])
        depth[275, 0, 2] = 0.15
        with self.assertRaisesRegex(RuntimeError, "three loaded"):
            check_tactile(ticks, depth, pressure)
        depth[275, 0, 2] = 0.5
        depth[700, 1, 0] = 4.001
        with self.assertRaisesRegex(RuntimeError, "Invalid MT"):
            check_tactile(ticks, depth, pressure)
        depth[700, 1, 0] = 0.5
        depth[-1, 0, 0] = 0.5
        with self.assertRaisesRegex(RuntimeError, "after release"):
            check_tactile(ticks, depth, pressure)

    def test_same_tick_raw_pressure_and_surface_mapping(self):
        n = LABELS[-1][0]
        ticks = np.arange(1, n + 1)
        channels = np.zeros((n, 2, 451), np.float32)
        channels[:-120, :, :3] = 0.5
        tips = np.zeros((2, 5, 451), bool)
        tips[:, np.arange(5), np.arange(5)] = True
        data = {
            "ticks": ticks,
            "steps": ticks * 8,
            "sync_mm": np.zeros(n),
            "surface_mm": np.zeros(n),
            "channels": channels,
            "marker": np.ones((n, 2, 5, 100, 3)),
            "backend_slots": np.arange(5),
            "tip_channels": tips,
            "pressure": channels[:, :, :5].copy(),
            "depth_mm": channels[:, :, :5].copy(),
            "anatomical_digits": ["thumb", "index", "middle", "ring", "little"],
        }
        self.assertEqual(len(verify_mt(data)), len(GRASPS))
        for field in ("sync_mm", "surface_mm", "steps"):
            data[field][100] += 1
            with self.assertRaisesRegex(RuntimeError, "out of sync"):
                verify_mt(data)
            data[field][100] -= 1
        data["marker"][310, 0, 0] = 0
        with self.assertRaisesRegex(RuntimeError, "marker"):
            verify_mt(data)
        data["marker"][310, 0, 0] = 1
        channels[310, 0, 0] = 0
        with self.assertRaisesRegex(RuntimeError, "raw taxels"):
            verify_mt(data)
        tips[0, 1, 0] = True
        with self.assertRaisesRegex(RuntimeError, "mapping"):
            verify_mt(data)

    def test_whole_arm_safety_and_posture(self):
        robot = tuple(sorted(expected_links()))
        poses = np.zeros((3, len(robot), 7))
        poses[:, :, 2] = 1.1
        poses[:, :, 3:] = Rotation.from_euler("y", 60, degrees=True).as_quat()
        depths = {("cord_00", "right_index_DIP_Link", "rigid"): 0.49}
        self.assertEqual(check_robot(poses, depths, robot)["robot_links_reporting"], 66)
        for pair in [
            ("cord_00", "right_index_DIP_Link"),
            ("Link4_R", "bar"),
            ("Link4_R", "Link4_L"),
        ]:
            with self.subTest(pair=pair), self.assertRaises(RuntimeError):
                check_robot(poses, {(*pair, "rigid"): 0.51}, robot)
        poses[1, robot.index("Link4_L"), 2] = 1.271
        with self.assertRaisesRegex(RuntimeError, "Elbow"):
            check_robot(poses, depths, robot)
        poses[:, :, 2] = 1.1
        poses[1, robot.index("right_hand_base_link"), 3:] = Rotation.from_euler(
            "y", -10, degrees=True
        ).as_quat()
        with self.assertRaisesRegex(RuntimeError, "turned up"):
            check_robot(poses, depths, robot)
