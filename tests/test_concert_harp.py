"""Offline checks for the concert harp. No Kit session or instrument bank needed."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.io import wavfile
from scipy.spatial.transform import Rotation

from revobench.motion import FLEX
from revobench.tabletop import PAIRS, TASKS, ConcertHarp
from revobench.tabletop.concert_harp_audio import RATE, PhysicalDampEvent, render
from revobench.tabletop.concert_harp_model import (
    BOTTOM,
    CENTRES,
    COUNT,
    FINGERS,
    HZ,
    KNOT,
    LENGTHS,
    MIDI,
    RADIUS,
    SIDES,
    STRINGS,
    SUBSTEPS,
    TASK,
    TOP,
    Y,
)
from revobench.tabletop.concert_harp_motion import TICKS, part, plan
from revobench.tabletop.verify_concert_harp import (
    events,
    verify,
    verify_flexion,
    verify_mt,
)

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


def stages():
    return (
        Usd.Stage.Open(str(ROOT / "scenes/concert_harp.usda")),
        Usd.Stage.Open(str(ROOT / "models/concert_harp_physics.usdc")),
        Usd.Stage.Open(str(ROOT / "models/tabletop_revotron_physics.usdc")),
    )


def impulse():
    # Compact analytic spring response, independent of the controller and score.
    poses = np.zeros((96, 64, 7))
    velocities = np.zeros((96, 64, 6))
    poses[10:18, 12:14, 0] = 0.002
    poses[18:24, 12:14, 0] = -0.0006
    velocities[18:21, 12:14, 0] = -0.14
    rows = [
        (t, STRINGS[12], "left_middle_DIP_Link", "soft", 0.7, 1.9, 0.004, Y[6], KNOT[6] - 0.03)
        for t in range(11, 19)
    ]
    return rows, poses, velocities


def finger_fixture(links, names, side, attacks):
    """Independent joint rotations for exercising the measured flexion gates."""
    sign = 1 if side == "left" else -1
    palm = names.index(f"{side}_hand_base_link")
    links[:, palm, :3] = [0, 0.45, 1]
    links[:, names.index(f"{side}_thumb_DIP_Link"), 2] = 1.3
    for finger in (*FINGERS[1:], "little"):
        axis = np.asarray(FLEX[finger.title()]) * [sign, 1, sign]
        ids = [names.index(f"{side}_{finger}_{j}_Link") for j in ("MCP", "PIP", "DIP")]
        rest = Rotation.from_rotvec(np.outer([0.4, 0.95, 1.25], axis)).as_quat()
        closed = Rotation.from_rotvec(np.outer([0.9, 2.0, 2.6], axis)).as_quat()
        links[:, ids, 3:] = rest
        links[:, ids[-1], :3] = [0, 0.63, 1]
        for step, digit in attacks:
            if digit == finger:
                window = slice(step + 72, step + 96)
                links[window, ids, 3:] = closed
                links[window, ids[-1], 1] = 0.59


class TestConcertHarp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stages = stages()

    def test_peak_retains_loaded_fingers_after_string_release(self):
        task = ConcertHarp.__new__(ConcertHarp)
        task.robot, task.bodies = Mock(clock=1), Mock()
        task.order = [0]
        task.plan = [np.zeros((2, 28))]
        task.peak = np.zeros((2, 5))
        task.samples, task.velocities, task.links, task.contacts = [], [], [], []
        task.robot.hand.get_link_transforms.return_value = np.zeros((1, 66, 7))
        task.bodies.get_transforms.return_value = np.zeros((1, 7))
        task.bodies.get_velocities.return_value = np.zeros((1, 6))
        pairs = [(STRINGS[0], "left_index_DIP_Link"), ("right_middle_DIP_Link", STRINGS[1])]
        headers = [
            SimpleNamespace(
                actor0=a, actor1=b, collider0=0, collider1=0, num_contact_data=1, contact_data_offset=i
            )
            for i, (a, b) in enumerate(pairs)
        ]
        point = SimpleNamespace(
            impulse=(0, 0, 0.005), normal=(0, 0, 1), separation=0, position=(0, 0, 0)
        )
        task.robot.sim.get_contact_report.side_effect = [(headers, [point, point]), ([], [])]
        with patch(
            "revobench.tabletop.concert_harp.identify",
            side_effect=lambda name, _: (name, name.endswith("_DIP_Link")),
        ):
            task.step()
            task.robot.clock += 1
            task.step()
        expected = np.zeros_like(task.peak)
        expected[0, 1] = expected[1, 2] = 0.005 * HZ / SUBSTEPS
        np.testing.assert_allclose(task.peak, expected)
        np.testing.assert_array_equal(task.loads, np.zeros_like(expected))

    def test_kit_reference_contains_both_spans_of_every_string(self):
        from tests.run_tabletop_kit import displayed_points

        bodies = [self.stages[0].GetPrimAtPath("/World/Objects/" + name) for name in STRINGS]
        cache = UsdGeom.XformCache()
        # The string gauges differ, so their tessellations can have different sizes.
        spans = [displayed_points([body], cache) for body in bodies]
        np.testing.assert_array_equal(displayed_points(bodies, cache), np.concatenate(spans))
        centres = np.array([(p.min(axis=0) + p.max(axis=0)) / 2 for p in spans])
        np.testing.assert_allclose(centres[:, 1], np.repeat(Y, 2), atol=1e-7)
        np.testing.assert_allclose(centres[:, 2], CENTRES.ravel(), atol=1e-7)

    def test_native_scene(self):
        stages = self.stages
        visible, physical, robot = stages
        assert TASKS[TASK] is ConcertHarp
        assert PAIRS[ConcertHarp.target] == (STRINGS, STRINGS)
        assert ConcertHarp.robot == "tabletop_revotron"
        assert not visible.GetPrimAtPath("/World/Table").IsActive()
        assert not physical.GetPrimAtPath("/Table")
        assert len(STRINGS) == 64 and COUNT == 32
        assert np.all(np.diff(Y) < 0) and np.all(np.diff(Y, 2) > 0)
        assert np.all(np.diff(TOP - BOTTOM) < 0)
        assert (MIDI[1], MIDI[3], MIDI[7], MIDI[24]) == (38, 42, 49, 78)
        for key in ("Overview", "Profile", "Detail", "LeftPluck", "RightPluck"):
            assert UsdGeom.Camera.Get(visible, "/World/" + key)
        p = robot.GetPrimAtPath("/Physics")
        assert p.GetAttribute("physxScene:timeStepsPerSecond").Get() == HZ == 480
        assert p.GetAttribute("physxScene:solverType").Get() == "TGS"
        assert p.GetAttribute("physxScene:enableGPUDynamics").Get() is False
        assert (
            robot.GetPrimAtPath("/revotron_bimanual/root_joint")
            .GetAttribute("physxArticulation:enabledSelfCollisions")
            .Get()
        )

    def test_shared_frame_geometry(self):
        stages = self.stages
        visible, physical, _ = stages
        floor = []
        for part_prim in physical.GetPrimAtPath("/Frame").GetChildren():
            assert part_prim.HasAPI(UsdPhysics.CollisionAPI)
            mesh = visible.GetPrimAtPath("/World" + str(part_prim.GetPath()))
            for key in ("points", "faceVertexIndices", "faceVertexCounts"):
                np.testing.assert_array_equal(
                    part_prim.GetAttribute(key).Get(), mesh.GetAttribute(key).Get()
                )
            floor.append(np.asarray(mesh.GetAttribute("points").Get()).min(axis=0))
        bottom = np.min(floor, axis=0)
        assert bottom[2] == 0 and bottom[1] > 0.13
        for wood in ("Maple", "Walnut"):
            path = (
                visible.GetPrimAtPath("/World/Looks/" + wood + "/Grain")
                .GetAttribute("inputs:file")
                .Get()
            )
            assert Path(path.resolvedPath).is_file()
        for p in physical.Traverse():
            if p.HasAPI(UsdPhysics.CollisionAPI):
                assert p.GetAttribute("physxCollision:contactOffset").Get() == np.float32(0.00025)
                assert p.GetAttribute("physxCollision:restOffset").Get() == 0

    def test_passive_matched_spans(self):
        stages = self.stages
        visible, physical, _ = stages
        for idx, key in enumerate(STRINGS):
            k, j = divmod(idx, 2)
            path = "/Objects/" + key
            p = physical.GetPrimAtPath(path)
            assert p.GetAttribute("physics:rigidBodyEnabled").Get() is True
            assert p.GetAttribute("physics:kinematicEnabled").Get() is False
            assert p.GetAttribute("physxRigidBody:disableGravity").Get() is False
            assert p.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
            assert p.GetAttribute("physxContactReport:threshold").Get() == 0
            assert p.GetAttribute("physics:mass").Get() > 0
            shape = UsdGeom.Capsule.Get(physical, path + "/Gut")
            visual = UsdGeom.Capsule.Get(visible, "/World" + path + "/Gut")
            assert shape.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
            assert shape.GetHeightAttr().Get() == visual.GetHeightAttr().Get() == LENGTHS[k, j]
            assert shape.GetRadiusAttr().Get() == visual.GetRadiusAttr().Get() == RADIUS[k]
            assert shape.GetAxisAttr().Get() == visual.GetAxisAttr().Get() == "Z"
            np.testing.assert_allclose(
                shape.ComputeLocalToWorldTransform(0),
                visual.ComputeLocalToWorldTransform(0),
                atol=1.0e-8,
            )
            r, _, b = visual.GetDisplayColorAttr().Get()[0]
            if k % 7 == 0:
                assert r > 4 * b
            elif k % 7 == 3:
                assert b > 4 * r
            else:
                assert min(r, b) > 0.4
            joint = UsdPhysics.RevoluteJoint.Get(physical, "/Suspension/" + key)
            assert joint.GetAxisAttr().Get() == "Y"
            assert [str(t) for t in joint.GetBody1Rel().GetTargets()] == [path]
            drive = UsdPhysics.DriveAPI.Get(joint.GetPrim(), "angular")
            assert drive.GetTargetVelocityAttr().Get() == drive.GetTargetPositionAttr().Get() == 0
            assert drive.GetStiffnessAttr().Get() > 0 and drive.GetDampingAttr().Get() > 0
            np.testing.assert_allclose(
                joint.GetLocalPos0Attr().Get(), [0, Y[k], (BOTTOM, TOP)[j][k]], atol=1.0e-7
            )
        for i in range(COUNT):
            seam = UsdPhysics.Joint.Get(physical, f"/Suspension/bridge_{i:02}")
            assert seam.GetBody0Rel().GetTargets()[0].name == STRINGS[2 * i]
            assert seam.GetBody1Rel().GetTargets()[0].name == STRINGS[2 * i + 1]

    def test_public_ik_and_playable_range(self):
        stages = self.stages
        base = stages[2].GetPrimAtPath("/revotron_bimanual")
        robot = SimpleNamespace(arms=[], home=[], bounds=[])
        for side, suffix, sign in (("left", "L", 1), ("right", "R", -1)):

            def pose(name, parent=base):
                return np.asarray(
                    UsdGeom.Xformable(parent.GetChild(name)).GetLocalTransformation()
                ).T

            chain = np.stack([pose(f"Link{i}_{suffix}") for i in range(1, 8)])
            mount = np.linalg.inv(chain[-1]) @ pose(side + "_hand_base_link")
            chain[1:] = np.linalg.inv(chain[:-1]) @ chain[1:]
            axes = np.zeros((7, 3))
            axes[:, 2] = [sign, 1, sign, 1, sign, 1, sign]
            robot.arms.append((chain, axes, mount))
            joints = [f"Joint{i}_{suffix}" for i in range(1, 8)]
            for f in (*FINGERS, "little"):
                first = ("CMP", "CMR") if f == "thumb" else ("MPR",)
                joints.extend(f"{side}_{f}_{j}_joint" for j in (*first, "MCP", "PIP", "DIP"))
            parts = [base.GetChild("joints").GetChild(j) for j in joints]
            robot.home.append(
                [j.GetAttribute("drive:angular:physics:targetPosition").Get() for j in parts]
            )
            robot.bounds.append(
                [
                    [j.GetAttribute("physics:" + k + "Limit").Get() for k in ("lower", "upper")]
                    for j in parts
                ]
            )
        robot.home = np.deg2rad(robot.home)
        robot.bounds = np.deg2rad(robot.bounds)
        q = plan(robot)
        assert q.shape == (TICKS, 2, 28) and np.isfinite(q).all()
        assert (q >= robot.bounds[:, :, 0]).all() and (q <= robot.bounds[:, :, 1]).all()
        assert 14 <= len(q) * SUBSTEPS / HZ <= 18
        assert len(part(0)) == 25 and len(part(1)) == 17
        assert [MIDI[k] for _, k, _ in part(1)[:8]] == [78, 76, 74, 73, 71, 69, 71, 73]
        assert [MIDI[k] for _, k, _ in part(0)[:16:2]] == [50, 45, 47, 42, 43, 38, 43, 45]
        for i in range(2):
            assert {f for _, _, f in part(i)} == {1, 2, 3, 4}

    def test_release_and_rebound(self):
        rows, poses, v = impulse()
        plucks, damps = events(rows, poses, v)
        assert damps == [PhysicalDampEvent(11, 6)]
        (e,) = plucks
        assert (e.step, e.string, e.hand, e.finger) == (19, 6, "left", "middle")
        assert e.deflection_mm == 4 and e.rebound_m_s == 0.28 and 0 < e.beta < 1
        assert events([], poses, v) == ([], [])
        assert not events(rows, poses, v * 0)[0]
        poses[18:] = 0
        assert not events(rows, poses, v)[0]

    def test_shell_and_little_never_sound(self):
        rows, poses, v = impulse()
        shell = [(*r[:3], "rigid", *r[4:]) for r in rows]
        assert events(shell, poses, v) == ([], [])
        with self.assertRaisesRegex(RuntimeError, "fingertip"):
            events([(*r[:2], "left_little_DIP_Link", *r[3:]) for r in rows], poses, v)

    def test_modal_silence_clock_and_damping(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        plucks, damps = events(*impulse())
        silent, _ = render([], damps, HZ)
        assert silent.shape == (RATE, 2) and not silent.any()
        pcm, meta = render(plucks, damps, HZ, tmp_path)
        onset = round(19 * RATE / HZ)
        assert meta["source"] == "modal" and meta["onsets"] == [onset]
        assert not pcm[:onset].any() and pcm[onset : onset + 50].any()
        assert not np.array_equal(pcm[:, 0], pcm[:, 1])
        damped, _ = render(plucks, [PhysicalDampEvent(90, 6)], HZ)
        assert np.max(abs(damped[RATE // 2 :])) < 0.01 * np.max(abs(pcm[RATE // 2 :]))

    def test_sample_and_hall(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        plucks, damps = events(*impulse())
        for name in ("concert_harp", "ir"):
            (tmp_path / name).mkdir()
        impulse_response = np.zeros((512, 2), np.int16)
        impulse_response[128] = [5000, 10000]
        voice = np.zeros((4096, 2), np.int16)
        voice[64:164] = 12000
        wavfile.write(tmp_path / "concert_harp/KSHarp_B2_mf1.wav", RATE, voice)
        wavfile.write(tmp_path / "ir/musikvereinsaal.wav", RATE, impulse_response)
        pcm, meta = render(plucks, damps, HZ, tmp_path)
        assert meta["source"] == "VCSL" and meta["hall_ir"]
        start = meta["onsets"][0]
        assert (
            not pcm[:start].any()
            and pcm[start : start + 100].any()
            and pcm[start + 128 : start + 215].any()
        )

    def test_follow_through_requires_motion_after_release(self):
        names = ["left_hand_base_link", "left_thumb_DIP_Link"]
        names += [
            f"left_{f}_{j}_Link"
            for f in (*FINGERS[1:], "little")
            for j in ("MPR", "MCP", "PIP", "DIP")
        ]
        links = np.zeros((1300, len(names), 7))
        links[:, :, 6] = 1
        event = SimpleNamespace(step=901, hand="left", finger="index")
        finger_fixture(links, names, "left", [(900, "index")])
        result = verify_flexion(links, names, "left", [event])
        self.assertEqual(result["closures"], 1)
        self.assertAlmostEqual(result["dip_towards_palm_mm"][0], 40)
        dip = names.index("left_index_DIP_Link")
        links[:, dip, 1] = 0.63
        with self.assertRaisesRegex(RuntimeError, "follow-through"):
            verify_flexion(links, names, "left", [event])
        links[972:996, dip, 1] = 0.59
        links[-1, names.index("left_little_DIP_Link"), 3:] = [0, 0, 0, 1]
        with self.assertRaisesRegex(RuntimeError, "Unarched"):
            verify_flexion(links, names, "left", [event])

    def test_trace_and_tactile_guards(self):
        """Use independent triangular displacements to exercise negative gates."""
        base = self.stages[2].GetPrimAtPath("/revotron_bimanual")
        names = [
            p.GetName()
            for p in base.GetChildren()
            if p.GetAttribute("physxContactReport:threshold").Get() == 0
        ]
        n = SUBSTEPS * TICKS
        links = np.zeros((n, 66, 7), np.float32)
        links[:, :, 6] = 1
        poses = np.zeros((n, 64, 7), np.float32)
        poses[:, :, 6] = 1
        poses[:, :, 1] = np.repeat(Y, 2)
        poses[:, :, 2] = CENTRES.ravel()
        velocities = np.zeros((n, 64, 6), np.float32)
        contacts = []
        mt = np.zeros((TICKS, 2, 5, 3))
        for i, side in enumerate(SIDES):
            sign = 1 - 2 * i
            links[:, names.index(("Link4_L", "Link4_R")[i]), 2] = 1.08
            r = Rotation.from_euler("xzy", [-90, -14, 7], degrees=True).as_matrix()
            if i:
                r = np.diag([-1, 1, 1]) @ r @ np.diag([1, -1, 1])
            links[:, names.index(side + "_hand_base_link"), 3:] = Rotation.from_matrix(r).as_quat()
            links[:, names.index(side + "_index_MCP_Link"), 2] = 1.15
            links[:, names.index(side + "_little_MCP_Link"), 2] = 1.08
            finger_fixture(
                links, names, side, [(tick * SUBSTEPS, FINGERS[f - 1]) for tick, _, f in part(i)]
            )
            for tick, k, f in part(i):
                stop = tick * SUBSTEPS
                name = f"{side}_{FINGERS[f - 1]}_DIP_Link"
                pos = [sign * 0.004, Y[k], KNOT[k] - 0.018]
                links[stop - 9 : stop, names.index(name), :3] = pos
                poses[stop - 9 : stop, 2 * k : 2 * k + 2, 0] = sign * 0.002
                poses[stop : stop + 4, 2 * k : 2 * k + 2, 0] = -sign * 0.0005
                velocities[stop : stop + 4, 2 * k : 2 * k + 2, 0] = -sign * 0.12
                mt[tick - 1, i, f - 1] = [1.8, 0.25, 0.33]
                contacts.extend(
                    (s, STRINGS[2 * k], name, "soft", 0.55, 1.8, *pos)
                    for s in range(stop - 8, stop + 1)
                )
        contacts.sort()

        def check():
            return verify(
                names=names, links=links, poses=poses, velocities=velocities, contacts=contacts
            )

        result = check()
        self.assertEqual(result["hands"], {"left": 25, "right": 17})
        self.assertEqual(result["hit_rate"], 1)
        plucks, _ = events(contacts, poses, velocities)
        steps = np.arange(8, n + 1, 8)
        self.assertEqual(verify_mt(plucks, n, steps, mt)["frame_lag"], 0)
        with self.assertRaisesRegex(RuntimeError, "delayed"):
            verify_mt(plucks, n, steps + 8, mt)
        with self.assertRaisesRegex(RuntimeError, "synchronous"):
            verify_mt(plucks, n, steps, mt * [1, 0, 1])
        links[0, names.index("Link4_L"), 2] = 1.28
        with self.assertRaisesRegex(RuntimeError, "Elbow"):
            check()
        links[0, names.index("Link4_L"), 2] = 1.08
        contacts.append((1, "Link4_R", "Walnut", "rigid", 0.3, 0.01, 0, 0, 1))
        with self.assertRaisesRegex(RuntimeError, "unintended"):
            check()
        contacts.pop()
        last_step = contacts[-1][0]
        contacts[:] = [c for c in contacts if c[0] < last_step - 8 or c[2].startswith("left_")]
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            check()
