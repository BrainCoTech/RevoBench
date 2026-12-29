"""Physical construction, measured string acoustics and offline rejection tests."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.io import wavfile
from scipy.spatial.transform import Rotation

from revobench.tabletop import PAIRS, TASKS, ConcertCello
from revobench.tabletop import concert_cello_audio as audio
from revobench.tabletop import concert_cello_motion as motion
from revobench.tabletop import verify_concert_cello as verify
from revobench.tabletop.concert_cello import BODIES, CONTACT

ROOT = Path(__file__).parents[1] / "src" / "revobench"


def model():
    return Usd.Stage.Open(str(ROOT / "models" / "concert_cello_physics.usdc"))


def sliding(speed=0.15, stop=0.0, length=144):
    """Known moving hair on A with both contact header orderings."""
    poses = np.zeros((length, 2, 7))
    poses[:, :, 6] = 1
    poses[:, 1, 1] = -speed * np.arange(length) / 480
    records = []
    for i in range(length):
        records.append(
            (
                i,
                "cello_bow",
                "cello",
                "hair",
                "string_A",
                False,
                0.7,
                0,
                [0.08, -0.02, 0.05],
                [1, 0, 0],
            )
        )
        if stop:
            records.append(
                (
                    i,
                    "cello",
                    "left_index_DIP_Link",
                    "string_A",
                    "pad",
                    True,
                    0.2,
                    1,
                    [0.063, -0.014, (690 - stop) / 1000],
                    [1, 0, 0],
                )
            )
    return poses, np.array(records, dtype=CONTACT)


class ConcertCelloTests(unittest.TestCase):
    def test_registration_and_table_free_stage(self):
        assert TASKS["concert_cello"] is ConcertCello
        assert PAIRS[ConcertCello.target] == BODIES
        assert ConcertCello.robot == "tabletop_revotron"
        stage = Usd.Stage.Open(str(ROOT / "scenes" / "concert_cello.usda"))
        assert not stage.GetPrimAtPath("/World/Table").IsActive()
        for view in ("Overview", "Profile", "LeftFingering", "RightBowGrip", "BowString"):
            assert stage.GetPrimAtPath("/World/" + view).IsA(UsdGeom.Camera)
        physics = model()
        for name in BODIES:
            body = physics.GetPrimAtPath("/Objects/" + name)
            obj = stage.GetPrimAtPath("/World/Objects/" + name)
            assert body.GetChildrenNames() == obj.GetChildrenNames()
            assert body.GetAttribute("physxContactReport:threshold").Get() == 0
            np.testing.assert_allclose(
                UsdGeom.Xformable(obj).GetLocalTransformation(),
                UsdGeom.Xformable(body).GetLocalTransformation(),
                atol=2e-7,
            )
            for shape in body.GetChildren():
                assert shape.GetAttribute("physics:collisionEnabled").Get()
                assert np.isclose(shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025)
                assert shape.GetAttribute("physxCollision:restOffset").Get() == 0
                render = obj.GetChild(shape.GetName())
                assert render.IsA(UsdGeom.Mesh)
                if shape.IsA(UsdGeom.Mesh):
                    assert shape.GetAttribute("physics:approximation").Get() == "convexHull"
                    for key in ("points", "faceVertexIndices", "faceVertexCounts"):
                        np.testing.assert_array_equal(
                            shape.GetAttribute(key).Get(), render.GetAttribute(key).Get()
                        )
        assert (ROOT / "textures" / "concert_cello_spruce.png").is_file()

    def test_passive_endpin_and_free_bow(self):
        stage = model()
        verify.audit_stage(stage)
        assert [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)] == [
            "/Socket"
        ]
        assert np.isclose(motion.ANCHOR[2], 9.0)
        for name, mass in zip(BODIES, (3.15, 0.082), strict=True):
            body = stage.GetPrimAtPath("/Objects/" + name)
            assert np.isclose(body.GetAttribute("physics:mass").Get(), mass)
            assert body.GetAttribute("physics:rigidBodyEnabled").Get()
            for attr in (
                "physics:kinematicEnabled",
                "physxRigidBody:disableGravity",
                "physxRigidBody:sleepThreshold",
            ):
                assert body.GetAttribute(attr).Get() == 0
        for name, values in (
            ("frog", (0.95, 0.85, 0)),
            ("leather", (0.95, 0.85, 0)),
            ("hair", (0.35, 0.28, 0)),
        ):
            shape = stage.GetPrimAtPath("/Objects/cello_bow/" + name)
            (path,) = shape.GetRelationship("material:binding:physics").GetTargets()
            material = stage.GetPrimAtPath(path)
            np.testing.assert_allclose(
                [
                    material.GetAttribute("physics:" + k).Get()
                    for k in ("staticFriction", "dynamicFriction", "restitution")
                ],
                values,
            )

    def test_stage_rejects_cheating(self):
        for fault in ("weld", "kinematic", "drive"):
            with self.subTest(fault=fault):
                self.reject_stage(fault)

    def reject_stage(self, fault):
        stage = model()
        stage.SetEditTarget(stage.GetSessionLayer())
        if fault == "weld":
            j = UsdPhysics.FixedJoint.Define(stage, "/BadJoint")
            j.CreateBody0Rel().SetTargets(["/Objects/cello_bow"])
        elif fault == "kinematic":
            stage.GetPrimAtPath("/Objects/cello_bow").GetAttribute("physics:kinematicEnabled").Set(
                True
            )
        else:
            UsdPhysics.DriveAPI.Get(
                stage.GetPrimAtPath("/Socket"), "rotX"
            ).GetTargetVelocityAttr().Set(1)
        with self.assertRaises(RuntimeError):
            verify.audit_stage(stage)

    def test_string_length_arc_and_bow_reach(self):
        stage = model()
        assert 14 <= motion.TICKS / 60 <= 18
        assert set(motion.COURSES) == set(range(4))
        assert len(motion.NOTES) == 42
        for i, (name, angle) in enumerate(zip("CGDA", (25, 11, -8, -26), strict=True)):
            capsule = stage.GetPrimAtPath("/Objects/cello/string_" + name)
            assert capsule.IsA(UsdGeom.Capsule)
            a, b = motion.string(i, 0), motion.string(i, 690)
            assert np.isclose(capsule.GetAttribute("height").Get(), np.linalg.norm(a - b) / 1000)
            assert a[2] - b[2] == 690
            pos, rot = motion.tangent(angle, 224)
            points = np.array(
                [motion.BRIDGE + motion.FRAME @ motion.string(j, 632) for j in range(4)]
            )
            gaps = (pos - points) @ rot[:, 0] - motion.HAIR - motion.RADII
            assert np.argmin(gaps) == i and np.isclose(gaps[i], 0, atol=1e-9)
            assert np.delete(gaps, i).min() > 0.1

    def test_pressure_weighted_moving_instrument_and_stops(self):
        p, c = sliding(stop=80)
        extra = c.copy()
        extra["force"][::2] = 0.35
        extra["point"][::2, 2] = 0.065
        extra["point"][1::2, 2] = 0.56
        c = np.r_[c, extra]
        # A common frame rotation and translation do not bow the string.
        rot = Rotation.from_euler("xyz", [0.2, -0.4, 0.9])
        offset = np.arange(len(p))[:, None] * [0.003, -0.005, 0.001]
        p[:, :, :3] = p[:, :, :3] @ rot.as_matrix().T + offset[:, None]
        p[:, :, 3:] = rot.as_quat()
        c["point"] = rot.apply(c["point"]) + offset[c["step"]]
        d = audio.measure(p, c)
        for name, expected in (
            ("speed_m_s", 0.15),
            ("force_N", 1.05),
            ("stop_mm", 130),
            ("frequency_hz", 220 * 690 / 560),
        ):
            np.testing.assert_allclose(d[name][:, 3], expected, atol=1e-4)
        np.testing.assert_allclose(d["point_mm"][:, 3, 2], 55, atol=1e-4)
        (event,) = audio.events(d)
        assert event["direction"] == "down" and event["string"] == "A"

    def test_acoustics_require_force_and_speed(self):
        p, c = sliding(0)
        assert not audio.synthesize(audio.measure(p, c)).any()
        p, c = sliding()
        c["force"] = 0
        assert not audio.synthesize(audio.measure(p, c)).any()
        c["ca"] = "leather"
        c["force"] = 5
        assert not audio.synthesize(audio.measure(p, c)).any()

    def test_pcm_tracks_unquantized_finger_and_direction(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        tmp_path = Path(folder.name)
        for speed, stop in ((0.14, 0), (-0.14, 124.3)):
            data = audio.measure(*sliding(speed, stop, length=480))
            wave = audio.synthesize(data)
            assert wave.shape == (48000, 2) and 0 < np.max(abs(wave)) < 1
            assert np.any(wave[:, 0] != wave[:, 1])
            assert np.isclose(
                np.argmax(abs(np.fft.rfft(wave[:, 0]))), 220 * 690 / (690 - stop), atol=1
            )
            assert audio.events(data)[0]["direction"] == ("up" if speed < 0 else "down")
            np.testing.assert_array_equal(wave, audio.synthesize(data, tmp_path))
        audio.export(data, tmp_path)
        rate, pcm = wavfile.read(tmp_path / "concert_cello_bach_prelude.wav")
        assert rate == 48000 and pcm.dtype == np.int16 and pcm.shape == wave.shape
        assert np.isclose(
            json.loads((tmp_path / "bow_events.json").read_text())[0]["stop_mm"], 124.3
        )

    def test_optional_local_arco_bank(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        tmp_path = Path(folder.name)
        data = audio.measure(*sliding())
        sample = np.sin(2 * np.pi * 220 * np.arange(24000) / 24000)
        wavfile.write(tmp_path / "test.wav", 24000, (sample * 20000).astype(np.int16))
        index = {"cello_arco": [{"path": "test.wav", "midi": 57, "dyn": "mf", "bow": "DOWN"}]}
        (tmp_path / "sample_index.json").write_text(json.dumps(index))
        assert not np.allclose(audio.synthesize(data, tmp_path), audio.synthesize(data))
        data["force_N"] *= 0
        assert not audio.synthesize(data, tmp_path).any()

    def test_tactile_review_rejects_single_frame_dropout_or_lag(self):
        frames = motion.TICKS
        mt = np.ones((frames, 2, 5, 3))
        pressure = np.ones((frames, 2, 451))
        steps = np.arange(1, frames + 1) * 8
        assert verify.tactile(mt, pressure, steps)["delay_frames"] == 0
        with self.assertRaises(RuntimeError):
            verify.tactile(mt, pressure, steps - 8)
        for channel in range(3):
            bad = mt.copy()
            bad[317, 0, :3, channel] = 0
            with self.assertRaises(RuntimeError):
                verify.tactile(bad, pressure, steps)

    def test_performance_rejects_wrong_pitch_extra_string_or_reversed_strokes(self):
        steps = motion.TICKS * 8
        beat = (np.arange(1, steps + 1) / 8 - motion.LEAD) / motion.SPAN
        i = np.clip(np.floor(beat).astype(int), 0, len(motion.NOTES) - 1)
        strings = motion.COURSES[i]
        active = np.eye(4)[strings]
        hz = 440 * 2.0 ** ((motion.NOTES[i] - 69) / 12)
        stop = motion.SCALE * (1 - audio.FUNDAMENTALS[strings] / hz)
        data = {
            "force_N": active * 0.6,
            "speed_m_s": active * np.where(i % 2, -0.16, 0.16)[:, None],
            "point_mm": np.full((steps, 4, 3), 48.0),
            "stop_N": active * (stop[:, None] > 0),
            "stop_mm": active * stop[:, None],
            "frequency_hz": active * hz[:, None],
        }
        assert verify.performance(data)["within_15_cents"] == 1
        for key in ("force_N", "frequency_hz", "stop_N", "speed_m_s", "point_mm"):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                bad = data[key].copy()
                if key == "speed_m_s":
                    bad = abs(bad)
                elif key == "frequency_hz":
                    bad *= 2 ** (1 / 12)
                else:
                    bad[:] = 0
                verify.performance({**data, key: bad})
        with self.assertRaises(RuntimeError):
            verify.performance({**data, "force_N": data["force_N"] + 0.2})

    def test_contact_audit_rejects_box_self_and_ground_contacts(self):
        names = ["Link4_L", "Link4_R", "left_index_DIP_Link"]
        links = np.zeros((2, len(names), 7))
        links[:, :, 2] = 1
        for body, collider in (
            ("cello", "spruce_5"),
            ("Link4_R", "shell"),
            ("floor", "floor"),
            ("cello_bow", "hair"),
        ):
            rows = np.array(
                [(0, names[2], body, "pad", collider, True, 1.0, 0, [0] * 3, [0, 0, 1])],
                dtype=CONTACT,
            )
            with (
                self.subTest(body=body),
                self.assertRaisesRegex(RuntimeError, "Forbidden robot collision"),
            ):
                verify.contact_audit(links, names, rows)

    def test_real_solving_configuration_and_56_targets(self):
        stage = Usd.Stage.Open(str(ROOT / "models" / "tabletop_revotron_physics.usdc"))
        scene = stage.GetPrimAtPath("/Physics")
        assert scene.GetAttribute("physxScene:timeStepsPerSecond").Get() == 480
        assert scene.GetAttribute("physxScene:solverType").Get() == "TGS"
        assert not scene.GetAttribute("physxScene:enableGPUDynamics").Get()
        root = stage.GetPrimAtPath("/revotron_bimanual")
        assert (
            root.GetChild("root_joint")
            .GetAttribute("physxArticulation:enabledSelfCollisions")
            .Get()
        )
        assert len([p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]) == 56
        assert (
            len(
                [
                    p
                    for p in root.GetChildren()
                    if p.HasAPI(UsdPhysics.RigidBodyAPI)
                    and p.GetAttribute("physxContactReport:threshold").Get() == 0
                ]
            )
            == 66
        )

    def test_controller_builds_reachable_60_hz_targets_from_native_frames(self):
        stage = Usd.Stage.Open(str(ROOT / "models" / "tabletop_revotron_physics.usdc"))
        base = stage.GetPrimAtPath("/revotron_bimanual")
        cache = UsdGeom.XformCache()

        def world(link):
            return np.asarray(cache.GetLocalToWorldTransform(base.GetChild(link))).T

        home = []
        arms = []
        limits = []
        for side, suffix, sign in (("left", "L", 1), ("right", "R", -1)):
            chain = np.stack([world(f"Link{i}_{suffix}") for i in range(1, 8)])
            palm = np.linalg.inv(chain[-1]) @ world(side + "_hand_base_link")
            chain[1:] = np.linalg.inv(chain[:-1]) @ chain[1:]
            axes = np.zeros((7, 3))
            axes[:, 2] = [sign, 1, sign, 1, sign, 1, sign]
            arms.append((chain, axes, palm))
            joints = [base.GetChild("joints").GetChild(f"Joint{i}_{suffix}") for i in range(1, 8)]
            home.append(
                [j.GetAttribute("drive:angular:physics:targetPosition").Get() for j in joints]
            )
            limits.append(
                [
                    [j.GetAttribute("physics:" + k + "Limit").Get() for k in ("lower", "upper")]
                    for j in joints
                ]
            )
        robot = SimpleNamespace(arms=arms, home=np.deg2rad(home))
        start, plan = motion.plan(robot)
        targets = np.stack([start] + [q for _, q in plan])
        low, high = np.moveaxis(np.deg2rad(limits), -1, 0)
        assert targets.shape == (motion.TICKS + 1, 2, 28)
        assert np.all((targets[:, :, :7] >= low) & (targets[:, :, :7] <= high))
        assert np.max(abs(np.diff(targets, axis=0))) * 60 < 2 * np.pi
        right = motion.Arm(robot, 1)
        palm = right.fk(start[1, :7])[-1] @ right.palm
        bow, _ = motion.ready_bow()
        # Smoothing the initial roll moves the palm slightly. The centre
        # of the winding must still lie inside one contact offset of its seat.
        seat = palm[:3, :3].T @ (bow - palm[:3, 3])
        assert np.linalg.norm(seat - [24.04, 2.72, 117.42]) < 0.25
