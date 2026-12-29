"""Synthetic 480 Hz contact histories and independent asset checks for the putt."""

import unittest
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from revobench.pip import get_pip_spec, pip_view, should_show_pip
from revobench.tabletop import PAIRS, TASKS, PuttGolfBall
from revobench.tabletop import verify_putt_golf_ball as v

HIT = 912  # zero-based sample
STEPS = 3280


def event(i, a, b, ca, cb, point, force=0.5, depth=0.01, normal=(0, 0, 1), kind="rigid"):
    return (i + 1, a, b, kind, force, depth, ca, cb, *point, *normal)


@lru_cache
def address():
    """A measured grip in the shaft frame, with finger poses from the robot USD."""
    # Each row gives the hand base (metres, xyzw), elbow and 21 joint angles.
    # fmt: off
    anchors = [
        (
            [-0.0505063, 0.0085834, 0.6921097, 0.9227984, 0.2339604, 0.1002211, 0.2892426],
            [-0.3117930, 0.1769240, 0.9599845],
            [
                [0.5218719, 1.3310993, 0.9357294, 0.1234810, 0.1790925],
                [-0.0949536, 0.6261236, 1.1745011, 1.4745252],
                [-0.1432133, 1.4255583, 1.0841559, 0.9279343],
                [-0.2065633, 1.5720935, 1.1513772, 0.5401610],
                [-0.3017592, 1.5728149, 1.2721257, 0.4818623],
            ],
        ),
        (
            [0.0499540, 0.0225906, 0.5349740, -0.1573906, -0.9304386, 0.3199064, 0.0846883],
            [0.1746882, 0.1057070, 0.9151171],
            [
                [0.3621479, 1.2613027, 0.9190735, 0.2150873, 0.0693301],
                [-0.0929968, 0.6504538, 1.2422090, 1.3759452],
                [-0.1395867, 1.4025253, 1.1217805, 0.9190035],
                [-0.2055517, 1.5608033, 1.1275605, 0.5483793],
                [-0.2998419, 1.5638037, 1.2168345, 0.4757636],
            ],
        ),
    ]
    # fmt: on
    stage = Usd.Stage.Open(str(v.MODELS / "tabletop_revotron_physics.usdc"))
    root = stage.GetPrimAtPath("/revotron_bimanual")
    cache = UsdGeom.XformCache()

    def rest(name):
        return np.array(cache.GetLocalToWorldTransform(root.GetChild(name))).T

    frames = {}
    joints = np.zeros((2, 28))
    for j, (side, (base, elbow, fingers)) in enumerate(zip(v.SIDES, anchors, strict=True)):
        suffix = side[0].upper()
        frames["Link4_" + suffix] = np.eye(4)
        frames["Link4_" + suffix][:3, 3] = elbow
        hand = side + "_hand_base_link"
        frames[hand] = np.eye(4)
        frames[hand][:3, 3] = base[:3]
        frames[hand][:3, :3] = Rotation.from_quat(base[3:]).as_matrix()
        for name in (side + "_connector_link", "Link7_" + suffix):
            frames[name] = frames[hand] @ np.linalg.inv(rest(hand)) @ rest(name)
        joints[j, 7:] = np.concatenate(fingers)
        for digit, angles in zip(v.DIGITS, fingers, strict=True):
            parent = hand
            prefix = ("CMP", "CMR") if digit == "thumb" else ("MPR",)
            for key, angle in zip((*prefix, "MCP", "PIP", "DIP"), angles, strict=True):
                part = f"{side}_{digit}_{key}"
                joint = root.GetChild("joints").GetChild(part + "_joint")
                child = part + "_Link"
                frame = frames[parent] @ np.linalg.inv(rest(parent)) @ rest(child)
                orientation = joint.GetAttribute("physics:localRot1").Get()
                rotation = Rotation.from_quat([*orientation.GetImaginary(), orientation.GetReal()])
                axis = joint.GetAttribute("physics:axis").Get() or "X"
                direction = rotation.apply(np.eye(3)["XYZ".index(axis)])
                target = joint.GetAttribute("drive:angular:physics:targetPosition").Get()
                delta = Rotation.from_rotvec(direction * (angle - np.deg2rad(target)))
                frame[:3, :3] = frame[:3, :3] @ delta.as_matrix()
                frames[child] = frame
                parent = child
    return frames, joints


def fixture():
    """A straight roll of 0.76 mm per substep followed by a drop into the cup."""
    n = STEPS
    t = np.arange(n)
    names = sorted(v.reporting_names())
    phases = (
        ["Ready"] * 3
        + ["Reach"] * 10
        + ["Surround grip"] * 4
        + ["Close hands"] * 5
        + ["Lift"] * 3
        + ["Address"] * 40
        + ["Backswing"] * 35
        + ["Putt"] * 20
        + ["Follow through"] * 18
        + ["Lift clear"] * 24
        + ["Watch ball"] * 248
    )
    poses = np.zeros((n, 3, 7))
    poses[:, :, :3] = v.ORIGIN
    poses[:, :, 6] = 1
    club, golf, _ = poses.transpose(1, 0, 2)
    club[:, 0] += (
        np.interp(t, [0, 200, 519, 799, HIT - 1, HIT + 30], [v.PARK, v.PARK, 26, 84, 13.5, 2])
        / 1000
    )
    club[:, 2] += np.interp(t, [0, 80, 200, 519, 700, 1103, 1295], [0, 0, 1, 1, 4, 4, 25]) / 1000
    arc = np.clip(club[:, 0] - v.ORIGIN[0] - 0.026, 0, 0.039)
    turn = Rotation.from_euler("y", -arc)
    grip = turn * v.ADDRESS
    axis = grip.as_matrix()[:, :, 2]
    club[:, 3:] = grip.as_quat()
    club[:, 2] += 1 - np.cos(arc)
    travel = np.clip((t - HIT + 1) * 0.76, 0, v.START - v.CUP_X)
    golf[:, 0] += (v.START - travel) / 1000
    lip = int(np.flatnonzero((golf[:, 0] - v.ORIGIN[0]) * 1000 < v.CUP_X + v.CUP_R)[0])
    bottom = lip + 50
    fall = np.clip((t - lip) / (bottom - lip), 0, 1) ** 2
    golf[:, 2] += (v.RADIUS - v.DEPTH * fall) / 1000
    golf[:, 3:] = Rotation.from_euler("y", -travel / v.RADIUS).as_quat()
    velocities = np.zeros((n, 3, 6))
    velocities[1:, :, :3] = np.diff(poses[:, :, :3], axis=0) * v.HZ
    velocities[1:, 1, 4] = -np.diff(travel) * v.HZ / v.RADIUS
    links = np.zeros((n, 66, 7))
    links[:, :, 6] = 1
    frames, angles = address()
    joints = np.tile(angles, (n, 1, 1))
    for name, transform in frames.items():
        pose = links[:, names.index(name)]
        pose[:, :3] = club[:, :3] + grip.apply(transform[:3, 3])
        pose[:, 3:] = (grip * Rotation.from_matrix(transform[:3, :3])).as_quat()
    contacts = []
    for i in t.tolist():
        contacts.append(event(i, "green", "Floor", "plinth", "Floor", [0, 0.6, 0]))
        if i < 80:
            contacts.append(event(i, "green", "putter", "fairway", "head", club[i, :3]))
        if i < lip or i > bottom:
            part = "backing" if i >= bottom else "fairway"
            pos = golf[max(0, i - 1), :3].copy()
            pos[2] = v.ORIGIN[2] - (v.DEPTH / 1000 if i >= bottom else 0)
            contacts.append(event(i, "green", "golf", part, "sphere", pos, normal=(0, 0, -1)))
        if i >= 100:
            for j, side in enumerate(v.SIDES):
                mid = club[i - 1, :3] + axis[i - 1] * (0.640 - 0.157 * j)
                radius = grip[i - 1].apply([(-1) ** j * 0.014, 0, 0])
                palm = side + "_hand_base_link"
                contacts.append(event(i, palm, "putter", "palm_rubber", "grip", mid - radius))
                for digit in v.DIGITS[:3]:
                    point = mid + radius
                    if digit == "thumb":
                        point = mid + grip[i - 1].apply([0, 0.012, -0.080])
                    name = f"{side}_{digit}_DIP_Link"
                    contacts.append(event(i, name, "putter", "pad", "grip", point, kind="soft"))
    pos = golf[HIT - 1, :3] + [v.RADIUS / 1000, 0, 0]
    force = -v.MASSES[1] * velocities[HIT, 1, 0] * v.HZ
    contacts.append(event(HIT, "putter", "golf", "face", "sphere", pos, force, normal=(1, 0, 0)))
    contacts.sort(key=lambda c: c[0])
    return {
        "poses": poses,
        "velocities": velocities,
        "links": links,
        "joints": joints,
        "names": names,
        "contacts": contacts,
        "masses": v.MASSES,
        "materials": [
            [v.METAL] * 5 + [v.GRIP],
            [v.BALL],
            [v.BACKING] * 3 + [v.WOOD] * 5 + [v.TURF] * v.SECTORS,
        ],
        "steps": n,
        "plan_ticks": n // 8,
        "phases": phases,
    }


def mt_example():
    ticks = 120
    steps = np.arange(1, ticks + 1) * 8
    depth = np.zeros((ticks, 2, 5))
    depth[:, :, :3] = 1
    pressure = np.zeros((ticks, 2, 451))
    pressure[:, :, :3] = 0.2
    pressure[:, :, 5] = 0.3
    regions = [d + "_tip" for d in v.DIGITS] + ["palm"] * 446
    return {
        "steps": steps,
        "sensor_steps": np.column_stack((steps, steps)),
        "targets": np.full((ticks, 2), "/World/Objects/putter"),
        "matrix_error": np.zeros(ticks),
        "depth_mm": depth,
        "marker_mm": depth / 2,
        "pressure": pressure,
        "regions": [regions, regions],
        "optical_steps": np.column_stack((steps, steps)) // 8,
        "result": {"work_steps": [100, 940]},
        "ticks": ticks,
    }


class PuttAudit(unittest.TestCase):
    def test_reach_rejects_extra_turns_even_with_the_same_final_pose(self):
        for side, degrees in (("left", 334), ("right", 379)):
            trace = fixture()
            hand = trace["links"][:, trace["names"].index(side + "_hand_base_link"), 3:]
            # Roll about the palm normal and back. Both endpoint poses and
            # inward normals stay unchanged, so neither can reveal the detour.
            outward = np.linspace(0, degrees / 2, 40)
            angles = np.r_[outward, outward[::-1]]
            start = 3 * v.SUBSTEPS
            samples = hand[start : start + len(angles)]
            samples[:] = (
                Rotation.from_quat(samples) * Rotation.from_euler("x", angles, degrees=True)
            ).as_quat()
            with self.subTest(side=side), self.assertRaisesRegex(RuntimeError, "Excessive hand"):
                v.verify(**trace)

    def test_reach_checks_palm_direction_elbows_and_quaternion_signs(self):
        trace = fixture()
        hand = trace["links"][:, trace["names"].index("left_hand_base_link"), 3:]
        hand[::2] *= -1
        result = v.check_reach(trace["links"], trace["names"], trace["joints"], trace["phases"])
        self.assertAlmostEqual(result["left"]["rotation_deg"], 0)
        original = hand[60].copy()
        hand[60] = (
            Rotation.from_euler("z", 50, degrees=True) * Rotation.from_quat(original)
        ).as_quat()
        with self.assertRaisesRegex(RuntimeError, "Palm turned outward"):
            v.verify(**trace)
        hand[60] = original
        trace["joints"][90, 1, 3] = 0.1
        with self.assertRaisesRegex(RuntimeError, "Reversed elbow"):
            v.verify(**trace)

    def test_parallel_palms_and_straight_thumbs(self):
        # Each defect lasts only one physics substep, with all loads intact.
        for issue, message in (
            ("splayed palms", "Palms must face"),
            ("across", "extend down"),
            ("hooked tip", "extend down"),
            ("flexed PIP", "extend down"),
            ("flexed DIP", "extend down"),
            ("off centre", "centred on paddle"),
            ("too close", "adjacent"),
            ("too far", "adjacent"),
        ):
            trace = fixture()
            sample = trace["links"][HIT]
            names = trace["names"]

            def link(name, sample=sample, names=names):
                return sample[names.index(name)]

            if issue == "splayed palms":
                for side, yaw in zip(v.SIDES, [0.15, -0.15], strict=True):
                    palm = link(side + "_hand_base_link")
                    rot = v.ADDRESS * Rotation.from_euler("z", yaw) * v.ADDRESS.inv()
                    palm[3:] = (rot * Rotation.from_quat(palm[3:])).as_quat()
            elif issue == "across":
                base = link("left_thumb_PIP_Link")[:3]
                link("left_thumb_DIP_Link")[:3] = base + [0.032, 0, 0]
            elif issue == "hooked tip":
                link("right_thumb_DIP_Link")[3:] = v.ADDRESS.as_quat()
            elif issue.startswith("flexed"):
                trace["joints"][HIT, 0, 10 if issue == "flexed PIP" else 11] = 1.1
            elif issue == "off centre":
                for joint in ("MCP", "PIP", "DIP"):
                    link(f"right_thumb_{joint}_Link")[0] -= 0.009
            else:
                offset = 0.003 if issue == "too close" else -0.003
                for name in names:
                    if name.startswith("right_") or name == "Link7_R":
                        link(name)[:3] += v.ADDRESS.apply([0, 0, 2 * offset])
                link("Link4_R")[:3] += v.ADDRESS.apply([0, 0, 2 * offset])
            with self.subTest(issue=issue), self.assertRaisesRegex(RuntimeError, message):
                v.verify(**trace)

    def test_thumb_contacts_must_be_on_the_flat(self):
        trace = fixture()
        club = trace["poses"][:, 0]
        pose = club[HIT - 1]
        for x, y, message in (
            (0, 14, "outside respective grip"),
            (14, 0, "flat front"),
            (0, -16, "flat front"),
            (10.5, 12, "flat front"),
        ):
            point = pose[:3] + v.ADDRESS.apply([x, y, 640]) / 1000
            with self.subTest(x=x, y=y), self.assertRaisesRegex(RuntimeError, message):
                v.check_grip([(HIT, 0, *point, True)], club)

    def test_forward_flat_and_rounded_back(self):
        self.assertEqual(v.GRIP_FRONT, 12)
        self.assertGreater(v.ADDRESS.apply([0, 1, 0])[1], 0.93)
        self.assertGreater(v.ADDRESS.apply([0, 1, 0])[2], 0.34)
        club = fixture()["poses"][:, 0]
        pose = club[HIT - 1]
        front = pose[:3] + v.ADDRESS.apply([0, 0.012, 0.640])
        rear = pose[:3] + v.ADDRESS.apply([0, -0.016, 0.640])
        v.check_grip([(HIT, 0, *front, 1), (HIT, 0, *rear, 2)], club)
        with self.assertRaisesRegex(RuntimeError, "flat front"):
            v.check_grip([(HIT, 0, *rear, 1)], club)
        with self.assertRaisesRegex(RuntimeError, "curl around"):
            v.check_grip([(HIT, 0, *front, 2)], club)

    def test_little_finger_must_be_above_the_index_on_both_hands(self):
        for side in v.SIDES:
            for joint, message in (("MCP", "Knuckles inverted"), ("DIP", "Fingers inverted")):
                trace = fixture()
                names = trace["names"]
                indices = [names.index(f"{side}_{d}_{joint}_Link") for d in v.DIGITS[1:]]
                sample = trace["links"][HIT]
                sample[indices] = sample[indices[::-1]]
                with self.subTest(side=side, joint=joint), self.assertRaisesRegex(
                    RuntimeError, message
                ):
                    v.verify(**trace)

    def test_forearm_bend_elbow_height_and_reversed_web(self):
        trace = fixture()
        names = trace["names"]
        axis = v.ADDRESS.apply([0, 0, 1])[None]
        for side in v.SIDES:
            suffix = side[0].upper()
            for fault in ("bend", "elbow", "web"):
                sample = trace["links"][HIT : HIT + 1].copy()
                elbow = sample[0, names.index("Link4_" + suffix), :3]
                wrist = sample[0, names.index("Link7_" + suffix), :3]
                if fault == "bend":
                    elbow[:] = wrist + [0, 0.31452, 0]
                elif fault == "elbow":
                    wrist[2] += 1.151 - elbow[2]
                    elbow[2] = 1.151
                else:
                    hand = sample[0, names.index(side + "_hand_base_link"), 3:]
                    hand[:] = (Rotation.from_quat(hand) * Rotation.from_euler("x", np.pi)).as_quat()
                with self.subTest(side=side, fault=fault), self.assertRaises(RuntimeError):
                    v.arm_alignment(side, sample, names, axis)

    def test_lead_index_must_stay_above_trailing_little_finger(self):
        trace = fixture()
        names = trace["names"]
        hand = trace["links"][HIT]
        # Preserve the order within each hand but cross the two rows of knuckles.
        for digit in v.DIGITS[1:]:
            hand[names.index(f"right_{digit}_MCP_Link"), :3] += v.ADDRESS.apply([0, 0, 0.11])
        with self.assertRaisesRegex(RuntimeError, "Hands must be adjacent"):
            v.verify(**trace)

    def test_adjacent_hands_and_pendulum(self):
        for issue in ("spread", "inverted", "wrist", "static elbow", "flat"):
            trace = fixture()
            names = trace["names"]
            links = trace["links"]
            if issue == "spread":
                for d in v.DIGITS:
                    links[HIT, names.index(f"left_{d}_DIP_Link"), 2] += 0.040
            elif issue == "inverted":
                links[HIT, names.index("right_little_DIP_Link"), 2] += 0.1
            elif issue == "wrist":
                palm = links[HIT, names.index("left_hand_base_link"), 3:]
                palm[:] = (Rotation.from_euler("z", -0.24) * Rotation.from_quat(palm)).as_quat()
            elif issue == "static elbow":
                links[:, names.index("Link4_R"), 0] = 0.26
            else:
                trace["poses"][519:900, 0, 2] = v.ORIGIN[2] + 0.009
            with self.subTest(issue=issue), self.assertRaises(RuntimeError):
                v.verify(**trace)

    def test_both_work_surfaces_are_forbidden(self):
        for surface in ("green", "Floor"):
            trace = fixture()
            trace["contacts"].append(event(44, "Link5_L", surface, "arm", "side", v.ORIGIN))
            with self.subTest(surface=surface), self.assertRaisesRegex(RuntimeError, "Robot hit"):
                v.verify(**trace)

    def test_only_physical_surfaces_can_support_the_club_or_arm(self):
        for a, b, ca, cb in (
            ("Link4_L", "stand", "arm", "side"),
            ("green", "putter", "backing", "head"),
            ("green", "putter", "rail_0", "head"),
        ):
            trace = fixture()
            trace["contacts"].append(event(24, a, b, ca, cb, v.ORIGIN))
            with self.subTest(part=ca), self.assertRaises(RuntimeError):
                v.verify(**trace)

    def test_sole_must_stay_low_and_clear(self):
        for step, lift in ((519, 6), (650, -4)):
            trace = fixture()
            dz = np.zeros(STEPS)
            dz[step - 6 : step + 7] = lift * np.hanning(13) / 1000
            trace["poses"][:, 0, 2] += dz
            trace["links"][:, :, 2] += dz[:, None]
            # Grip contact points use the pose just before the substep.
            for k, row in enumerate(trace["contacts"]):
                if row[7] == "grip" and dz[row[0] - 2]:
                    trace["contacts"][k] = (*row[:10], row[10] + dz[row[0] - 2], *row[11:])
            with self.subTest(step=step), self.assertRaisesRegex(RuntimeError, "Mallet|Sole"):
                v.verify(**trace)

    def test_pinch_or_hover_even_with_reported_forces(self):
        for issue in ("pinch", "hover", "open", "no palm", "shallow", "front wrap"):
            trace = fixture()
            names = trace["names"]
            links = trace["links"]
            if issue == "pinch":
                trace["joints"][HIT, 0, 13::4] = [0.65, 0.70, 0.74, 0.77]
            elif issue == "open":
                trace["joints"][HIT, 1, [14, 15]] = [0.25, 0.15]
            elif issue == "hover":
                links[HIT, names.index("right_hand_base_link"), 0] += 0.015
            elif issue == "shallow":
                links[HIT, names.index("left_ring_DIP_Link"), 0] -= 0.060
            elif issue == "front wrap":
                tip = links[HIT, names.index("right_index_DIP_Link")]
                tip[:3] += v.ADDRESS.apply([0, 0.030, 0])
            else:
                trace["contacts"] = [
                    c
                    for c in trace["contacts"]
                    if c[1] != "left_hand_base_link" or c[0] <= HIT - 8 or c[0] > HIT
                ]
            with self.subTest(issue=issue), self.assertRaisesRegex(RuntimeError, "pinch|[Pp]alm"):
                v.verify(**trace)

    def test_palm_sensor_cannot_be_replaced_by_tip_pressure(self):
        mt = mt_example()
        mt["pressure"][50, 1, 5:] = 0
        with self.assertRaisesRegex(RuntimeError, "palm pressure"):
            v.verify_mt(**mt)

    def test_straight_putt(self):
        result = v.verify(**fixture())
        self.assertEqual(result["strike_steps"], [HIT + 1] * 2)
        self.assertEqual(result["min_fingers"], [3, 3])
        self.assertLessEqual(result["max_palm_dot"], -0.45)
        low, high = result["hand_spacing_mm"]
        self.assertTrue(4 <= low <= high <= 6)
        for side in v.SIDES:
            seat = result["posture"][side]
            self.assertGreaterEqual(min(seat["min_thumb_down_cos"]), 0.80)
            self.assertLess(seat["max_thumb_offset_mm"], 10)
            self.assertLess(max(seat["max_thumb_flex_rad"]), 0.25)
            self.assertLessEqual(seat["max_wrist_bend_deg"], 35)
            self.assertLessEqual(seat["max_elbow_m"], 1.15)
            self.assertGreaterEqual(seat["min_web_cos"], 0.35)
            self.assertGreaterEqual(seat["min_hand_to_head_cos"], 0.65)
            self.assertLessEqual(seat["max_web_z"], -0.08)
            self.assertGreater(seat["min_index_drop_mm"], 0)
            self.assertEqual(seat["max_palm_gap_mm"], 0)
            self.assertGreater(min(seat["min_dip_bearing_deg"]), 100)
            self.assertGreater(min(seat["min_wrap_deg"]), 105)
            self.assertEqual(seat["min_palm_load_through_strike_n"], 0.5)
            self.assertGreater(np.array(seat["min_flex_rad"]).sum(1).min(), 3.1)
        self.assertEqual(result["safety"]["robot_links_reporting"], 66)
        self.assertEqual(result["safety"]["elbow_limit_m"], 1.15)
        self.assertAlmostEqual(result["rolling_ratio"], 1)
        self.assertGreater(result["rolling_mm"], 550)
        self.assertAlmostEqual(result["final_mm"][2], v.RADIUS - v.DEPTH)

    def test_one_hand_or_sham_grip(self):
        for side in v.SIDES:
            trace = fixture()
            trace["contacts"] = [
                c for c in trace["contacts"] if not (c[0] == HIT + 1 and c[1].startswith(side))
            ]
            with self.subTest(side=side), self.assertRaisesRegex(RuntimeError, "Both hands"):
                v.verify(**trace)
        trace = fixture()
        trace["contacts"] = [
            (*c[:4], 0, *c[5:]) if c[1].startswith("left_") else c for c in trace["contacts"]
        ]
        with self.assertRaisesRegex(RuntimeError, "Both hands"):
            v.verify(**trace)

    def test_sustained_push_or_second_strike(self):
        for times, message in ((range(1, 12), "Sustained push"), ([40], "Second strike")):
            trace = fixture()
            hit = next(c for c in trace["contacts"] if c[1:3] == ("putter", "golf"))
            trace["contacts"].extend((hit[0] + k, *hit[1:]) for k in times)
            with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                v.verify(**trace)

    def test_shaft_side_and_edge_hits(self):
        for part, message in (
            ("shaft", "non-striking"),
            ("head", "non-striking"),
            ("face", "flat striking"),
        ):
            trace = fixture()
            for j, c in enumerate(trace["contacts"]):
                if c[1:3] == ("putter", "golf"):
                    trace["contacts"][j] = (*c[:6], part, c[7], c[8], c[9] + 0.049, *c[10:])
            with self.subTest(part=part), self.assertRaisesRegex(RuntimeError, message):
                v.verify(**trace)

    def test_no_hand_deflection_or_rebound(self):
        for actor, part in (("left_index_DIP_Link", "pad"), ("green", "near"), ("Floor", "edge")):
            trace = fixture()
            trace["contacts"].append(event(HIT + 90, "golf", actor, "sphere", part, v.ORIGIN))
            with (
                self.subTest(actor=actor),
                self.assertRaisesRegex(RuntimeError, "obstacle|border"),
            ):
                v.verify(**trace)

    def test_skid_reversal_and_assistance(self):
        for issue in ("slide", "reverse", "boost", "no support", "already moving"):
            trace = fixture()
            ball = trace["poses"][:, 1]
            if issue == "slide":
                ball[:, 3:] = [0, 0, 0, 1]
            elif issue == "reverse":
                ball[HIT + 50, 0] += 0.001
            elif issue == "boost":
                trace["velocities"][HIT + 42, 1, 0] -= 0.1
            elif issue == "no support":
                trace["contacts"] = [
                    c for c in trace["contacts"] if not (c[0] == HIT + 55 and "golf" in c)
                ]
            else:
                trace["velocities"][200, 1, 1] = 0.01
            with self.subTest(issue=issue), self.assertRaises(RuntimeError):
                v.verify(**trace)

    def test_must_sink_and_rest_for_two_full_seconds(self):
        for issue in ("lip", "outside", "suspended", "late roll", "late spin"):
            trace = fixture()
            ball = trace["poses"][:, 1]
            if issue == "lip":
                ball[:, 2] = v.ORIGIN[2] + v.RADIUS / 1000
            elif issue == "outside":
                ball[:, 1] += np.clip(np.arange(STEPS) - HIT - 320, 0, 80) * 0.0005
            elif issue == "suspended":
                trace["contacts"] = [
                    c for c in trace["contacts"] if c[6] != "backing" or c[2] != "golf"
                ]
            elif issue == "late roll":
                trace["velocities"][-2 * v.HZ - 1, 1, 0] = 0.002
            else:
                trace["velocities"][-12, 1, 5] = 1
            with self.subTest(issue=issue), self.assertRaises(RuntimeError):
                v.verify(**trace)

    def test_safety_and_posture(self):
        for issue in ("elbow", "links", "palm", "self", "penetration", "material", "tilt"):
            trace = fixture()
            if issue == "elbow":
                trace["links"][45, trace["names"].index("Link4_R"), 2] = 1.151
            elif issue == "links":
                trace["names"][0] = "unknown"
            elif issue == "palm":
                trace["links"][HIT, trace["names"].index("left_hand_base_link"), 3:] = (
                    Rotation.from_euler("y", -90, degrees=True).as_quat()
                )
            elif issue == "self":
                trace["contacts"].append(event(50, "Link4_L", "Link4_R", "a", "b", v.ORIGIN))
            elif issue == "penetration":
                trace["contacts"].append(
                    event(10, "green", "Floor", "plinth", "Floor", [0, 0.6, 0], depth=0.51)
                )
            elif issue == "material":
                trace["materials"][0][-1] = v.METAL
            else:
                trace["poses"][:, 2, 3:] = Rotation.from_euler("y", 0.01).as_quat()
            with self.subTest(issue=issue), self.assertRaises(RuntimeError):
                v.verify(**trace)

    def test_tactile_coincidence_and_timing(self):
        result = v.verify_mt(**mt_example())
        self.assertEqual(result["lag_ticks"], 0)
        self.assertEqual(result["right"]["min_fingers"], 3)
        for issue in (
            "delay",
            "stale",
            "pose",
            "target",
            "pressure",
            "depth",
            "marker",
            "wrong finger",
        ):
            mt = mt_example()
            if issue == "delay":
                mt["sensor_steps"][40, 0] -= 8
            elif issue == "stale":
                mt["optical_steps"][62, 1] -= 1
            elif issue == "marker":
                mt["marker_mm"][50, 0] = 0
            elif issue == "pose":
                mt["matrix_error"][35] = 0.01
            elif issue == "target":
                mt["targets"][49, 1] = "/World/Objects/golf"
            elif issue == "pressure":
                mt["pressure"][61, 1] = 0
            elif issue == "depth":
                mt["depth_mm"][50, 0, 0] = 0.12
            else:
                mt["pressure"][54, 0, 2:4] = [0, 1]
            with self.subTest(issue=issue), self.assertRaises(RuntimeError):
                v.verify_mt(**mt)

    def test_multiple_contact_points_are_one_impact(self):
        trace = fixture()
        rows = trace["contacts"]
        j = next(i for i, c in enumerate(rows) if c[1:3] == ("putter", "golf"))
        c = rows.pop(j)
        # The second report uses the opposite actor order and normal.
        rows.append((*c[:4], c[4] / 2, *c[5:]))
        rows.append((c[0], c[2], c[1], c[3], c[4] / 2, c[5], c[7], c[6], *c[8:11], -1, 0, 0))
        result = v.verify(**trace)
        self.assertEqual(result["strike_steps"], [HIT + 1] * 2)
        self.assertGreater(result["gap_after_100ms_mm"], 10)

    def test_false_grip_or_impulse(self):
        for issue in ("shaft", "no thumb", "wrong point", "weak hit", "back face"):
            trace = fixture()
            for i, c in enumerate(trace["contacts"]):
                if c[0] != HIT + 1:
                    continue
                if c[1] == "left_thumb_DIP_Link":
                    if issue == "shaft":
                        trace["contacts"][i] = (*c[:7], "shaft", *c[8:])
                    elif issue == "no thumb":
                        trace["contacts"][i] = (*c[:4], 0, *c[5:])
                    elif issue == "wrong point":
                        trace["contacts"][i] = (*c[:8], c[8] + 0.05, *c[9:])
                if c[1:3] == ("putter", "golf"):
                    if issue == "weak hit":
                        trace["contacts"][i] = (*c[:4], 0.01, *c[5:])
                    elif issue == "back face":
                        trace["contacts"][i] = (*c[:11], -1, 0, 0)
            with self.subTest(issue=issue), self.assertRaises(RuntimeError):
                v.verify(**trace)

    def test_side_impact_cannot_be_disguised_as_ground_support(self):
        for shape in ("fairway", "cup_07", "backing"):
            trace = fixture()
            i = HIT + 80
            point = trace["poses"][i - 1, 1, :3] + [0, 0.0215, 0]
            trace["contacts"].append(
                event(i, "green", "golf", shape, "sphere", point, normal=(0, 1, 0))
            )
            with (
                self.subTest(shape=shape),
                self.assertRaisesRegex(RuntimeError, "Side assistance"),
            ):
                v.verify(**trace)

    def test_no_reset_or_short_recording(self):
        for issue in ("short", "nan", "split", "mass", "teleport", "shallow"):
            trace = fixture()
            if issue == "short":
                trace["steps"] -= 8
            elif issue == "nan":
                trace["poses"][345, 1, 3] = np.nan
            elif issue == "split":
                trace["phases"][68] = "Ready"
            elif issue == "mass":
                trace["masses"] = [0.185, 0.02, 3.8]
            elif issue == "teleport":
                trace["poses"][HIT + 10, 1, 0] -= 0.015
            else:
                trace["poses"][-100:, 1, 2] += 0.001
            with self.subTest(issue=issue), self.assertRaises(RuntimeError):
                v.verify(**trace)


class PuttControl(unittest.TestCase):
    def test_adaptive_closeups_follow_the_phase_not_the_action_title(self):
        spec = get_pip_spec(v.TASK)

        def status(phase):
            return f"{PuttGolfBall.actions[0]}  /  {phase}"

        for phase in ("Ready", "Reach", "Close hands", "Putt", "Watch ball"):
            self.assertEqual(
                should_show_pip(
                    spec, enabled=True, running=True, status_text=status(phase), mode="adaptive"
                ),
                phase not in ("Ready", "Reach"),
            )
        for phase in ("Close hands", "Address", "Backswing"):
            self.assertEqual(pip_view(spec, status(phase)), spec.view)
        impact = pip_view(spec, status("Putt"))
        roll = pip_view(spec, status("Follow through"))
        cup = pip_view(spec, status("Watch ball"))
        self.assertEqual(roll, pip_view(spec, status("Lift clear")))
        self.assertLess(impact.target[2], spec.view.target[2])
        self.assertLess(cup.target[0], roll.target[0])
        self.assertLess(roll.target[0], impact.target[0])
        self.assertAlmostEqual(cup.target[0], v.ORIGIN[0] + v.CUP_X / 1000, delta=0.02)

    def test_only_joint_targets_interpolated_between_60_hz_commands(self):
        task = PuttGolfBall.__new__(PuttGolfBall)
        # Exercise a non-trivial PhysX joint order. There are no object setters here.
        ids = np.arange(56).reshape(28, 2).T
        home = np.zeros((2, 28))
        goal = np.linspace(-0.02, 0.02, 56).reshape(2, 28)
        writes, samples = [], []

        def drive(target, instance):
            self.assertEqual(target.shape, (1, 56))
            np.testing.assert_array_equal(instance, [0])
            writes.append(target[0, ids].copy())

        def tick(q, label):
            task.robot.target = q
            for _ in range(8):
                task.before_step()
                task.robot.clock += 1

        task.robot = SimpleNamespace(
            hand=SimpleNamespace(set_dof_position_targets=drive),
            target=home,
            ids=ids,
            step=tick,
            clock=0,
        )
        task.drive = np.empty((1, 56), np.float32)
        task.instances = np.zeros(1, np.int32)
        task.peak = np.zeros((2, 5))
        task.plan = [("Putt", goal), ("Follow through", home)]
        task.frames = []
        task.sample = lambda: samples.append(task.robot.clock)
        task.step()
        task.step()
        self.assertEqual(samples, list(range(1, 17)))
        self.assertEqual(task.frames, ["Putt", "Follow through"])
        np.testing.assert_allclose(writes[:8], np.linspace(home, goal, 9)[1:], atol=1e-8)
        np.testing.assert_allclose(writes[8:], np.linspace(goal, home, 9)[1:], atol=1e-8)
        for sim, index in ((task.robot, 0), (object(), 0), (task.robot, 1)):
            with self.assertRaisesRegex(RuntimeError, "Reset"):
                next(task.run(sim, index))


class PuttAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Usd.Stage.Open(str(v.MODELS / (v.TASK + ".usdc")))
        cls.physics = Usd.Stage.Open(str(v.MODELS / (v.TASK + "_physics.usdc")))
        cls.scene = Usd.Stage.Open(str(v.MODELS.parent / "scenes" / (v.TASK + ".usda")))

    def test_viewer_registration_and_textures(self):
        self.assertIs(TASKS["putt_golf_ball"], PuttGolfBall)
        self.assertEqual(PuttGolfBall.robot, "tabletop_revotron")
        self.assertEqual(PAIRS[PuttGolfBall.target], ("putter", "putter"))
        self.assertEqual(len(v.reporting_names()), 66)
        for name in (
            "Overview",
            "Profile",
            "Impact",
            "Grip",
            "GripTop",
            "GripSide",
            "Detail",
            "Roll",
            "Final",
        ):
            self.assertTrue(self.scene.GetPrimAtPath("/World/" + name).IsA(UsdGeom.Camera))
        maps = [
            p.GetAttribute("inputs:file").Get()
            for p in self.model.Traverse()
            if p.GetName() == "atlas"
        ]
        self.assertEqual(len(maps), 5)
        for file in maps:
            self.assertTrue(file.path.startswith("../textures/") and file.resolvedPath)
        self.assertIn("../textures/proposal_65_book_ramp_ball_golf.png", [a.path for a in maps])

    def test_floor_and_pedestal_clearance(self):
        self.assertFalse(self.scene.GetPrimAtPath("/World/Table").IsActive())
        self.assertFalse(self.physics.GetPrimAtPath("/Table"))
        floor = self.physics.GetPrimAtPath("/Floor")
        self.assertTrue(UsdPhysics.CollisionAPI(floor).GetCollisionEnabledAttr().Get())
        for attr in ("size", "xformOp:translate", "xformOp:scale"):
            visible = self.scene.GetPrimAtPath("/World/Studio/Floor")
            self.assertEqual(floor.GetAttribute(attr).Get(), visible.GetAttribute(attr).Get())
        robot = Usd.Stage.Open(str(v.MODELS / "tabletop_revotron_physics.usdc"))
        base = robot.GetPrimAtPath("/revotron_bimanual/base_link")
        cache = UsdGeom.XformCache()
        # Two feet straddle the stand's low, projecting floor plate.
        import fcl

        def surface(mesh):
            m = np.asarray(cache.GetLocalToWorldTransform(mesh))
            points = np.asarray(mesh.GetAttribute("points").Get()) @ m[:3, :3] + m[3, :3]
            faces = np.asarray(mesh.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
            shape = fcl.BVHModel()
            shape.beginModel(len(faces), len(points))
            shape.addSubModel(points, faces)
            shape.endModel()
            return fcl.CollisionObject(shape)

        stand = [surface(m) for m in Usd.PrimRange(base) if m.IsA(UsdGeom.Mesh)]
        green = self.scene.GetPrimAtPath("/World/Objects/green")
        parts = [surface(m) for m in Usd.PrimRange(green) if m.IsA(UsdGeom.Mesh)]
        self.assertGreater(min(fcl.distance(a, b) for a in stand for b in parts), 0.03)
        bounds = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(green).ComputeAlignedRange()
        self.assertAlmostEqual(bounds.GetMin()[2], 0)
        self.assertAlmostEqual(bounds.GetMax()[2], 0.160)
        self.assertAlmostEqual(bounds.GetSize()[0], 1.284, places=6)
        self.assertEqual(v.START - v.CUP_X, 720)
        putter = self.scene.GetPrimAtPath("/World/Objects/putter")
        pose = np.array(cache.GetLocalToWorldTransform(putter))
        self.assertAlmostEqual(np.rad2deg(np.arcsin(pose[2, 2])), 70)

    def test_gravity_masses_and_colliders(self):
        bodies = self.physics.GetPrimAtPath("/Objects").GetChildren()
        self.assertEqual([p.GetName() for p in bodies], ["putter", "golf", "green"])
        self.assertFalse(any(p.IsA(UsdPhysics.Joint) for p in self.physics.Traverse()))
        self.assertEqual(len(self.physics.GetRootLayer().ListAllTimeSamples()), 0)
        self.assertEqual(len(self.model.GetRootLayer().ListAllTimeSamples()), 0)
        for body, mass, count in zip(bodies, (0.265, 0.0455, 32.0), (6, 1, 76), strict=True):
            rigid = UsdPhysics.RigidBodyAPI(body)
            self.assertTrue(rigid.GetRigidBodyEnabledAttr().Get())
            self.assertIs(rigid.GetKinematicEnabledAttr().Get(), False)
            self.assertIs(body.GetAttribute("physxRigidBody:disableGravity").Get(), False)
            self.assertEqual(body.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0)
            self.assertEqual(body.GetAttribute("physxContactReport:threshold").Get(), 0)
            self.assertAlmostEqual(UsdPhysics.MassAPI(body).GetMassAttr().Get(), mass)
            self.assertEqual(len(body.GetChildren()), count)
            for part in body.GetChildren():
                self.assertTrue(UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get())
                self.assertAlmostEqual(
                    part.GetAttribute("physxCollision:contactOffset").Get(), 0.00025
                )
                self.assertEqual(part.GetAttribute("physxCollision:restOffset").Get(), 0)
                material = (
                    UsdShade.MaterialBindingAPI(part).GetDirectBinding("physics").GetMaterial()
                )
                props = UsdPhysics.MaterialAPI(material.GetPrim())
                actual = [
                    props.GetStaticFrictionAttr().Get(),
                    props.GetDynamicFrictionAttr().Get(),
                    props.GetRestitutionAttr().Get(),
                ]
                expected = {
                    "grip": (0.95, 0.85, 0),
                    "sphere": v.BALL,
                    "backing": v.BACKING,
                    "plinth": v.BACKING,
                    "foot": v.BACKING,
                }
                if part.GetName().startswith(("rail_", "cabinet")):
                    default = v.WOOD
                else:
                    default = (0.28, 0.22, 0.35) if body.GetName() == "putter" else v.TURF
                np.testing.assert_allclose(actual, expected.get(part.GetName(), default))

    def test_identical_solid_geometry(self):
        # Every visible piece must have its own matching collider and vice versa.
        for body in self.physics.GetPrimAtPath("/Objects").GetChildren():
            shown = self.scene.GetPrimAtPath("/World" + str(body.GetPath()))
            np.testing.assert_allclose(
                UsdGeom.Xformable(shown).GetLocalTransformation(),
                UsdGeom.Xformable(body).GetLocalTransformation(),
            )
            self.assertEqual(shown.GetChildrenNames(), body.GetChildrenNames())
            for shape in body.GetChildren():
                mesh = UsdGeom.Mesh(shown.GetChild(shape.GetName()))
                self.assertTrue(mesh and mesh.ComputeVisibility() != "invisible")
                self.assertTrue(
                    UsdShade.MaterialBindingAPI(mesh).GetDirectBinding().GetMaterial()
                )
                np.testing.assert_allclose(mesh.GetLocalTransformation(), np.eye(4))
                xyz = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                if shape.IsA(UsdGeom.Mesh):
                    for attr in ("points", "faceVertexCounts", "faceVertexIndices"):
                        np.testing.assert_array_equal(
                            mesh.GetPrim().GetAttribute(attr).Get(),
                            shape.GetAttribute(attr).Get(),
                        )
                    self.assertEqual(
                        UsdPhysics.MeshCollisionAPI(shape).GetApproximationAttr().Get(),
                        "convexHull",
                    )
                elif shape.IsA(UsdGeom.Sphere):
                    self.assertAlmostEqual(UsdGeom.Sphere(shape).GetRadiusAttr().Get(), 0.0215)
                    np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), 0.0215, atol=1e-8)
                else:
                    self.assertTrue(shape.IsA(UsdGeom.Cube))
                    box = UsdGeom.Cube(shape)
                    matrix = np.array(box.GetLocalTransformation())
                    half = matrix.diagonal()[:3] * box.GetSizeAttr().Get() / 2
                    offsets = abs(xyz - matrix[3, :3])
                    np.testing.assert_allclose(offsets, np.tile(half, (len(xyz), 1)), atol=3e-8)
                    self.assertEqual(len(np.unique(xyz, axis=0)), 8)

    def test_playing_surface_and_open_cup(self):
        green = self.model.GetPrimAtPath("/World/Objects/green")
        top_area = 0
        for piece in green.GetChildren():
            mesh = UsdGeom.Mesh(piece)
            xyz = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) * 1000
            if piece.GetName().startswith(("rail_", "cabinet", "plinth", "foot")):
                self.assertLess(xyz[:, 2].max(), 0)
                continue
            if piece.GetName() == "backing":
                np.testing.assert_allclose(np.unique(xyz[:, 2]), [-57.5, -50], atol=1e-5)
                continue
            # Each point of the upper surface has its counterpart exactly 50 mm below.
            np.testing.assert_allclose(np.unique(xyz[:, 2]), [-50, 0], atol=1e-5)
            np.testing.assert_array_equal(
                np.unique(xyz[xyz[:, 2] == 0, :2], axis=0),
                np.unique(xyz[xyz[:, 2] < 0, :2], axis=0),
            )
            triangles = xyz[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
            cap = triangles[(triangles[:, :, 2] == 0).all(1)]
            top_area += np.cross(cap[:, 1] - cap[:, 0], cap[:, 2] - cap[:, 0])[:, 2].sum() / 2
            if piece.GetName().startswith("cup_") or piece.GetName() == "fairway":
                border = xyz[xyz[:, 2] == 0, :2] - [v.CUP_X, 0]
                inner = border[np.linalg.norm(border, axis=1) < 55]
                self.assertEqual(len(inner), 2)
                self.assertAlmostEqual(np.linalg.norm(inner.mean(axis=0)), 54, delta=3e-5)
        opening = 68 * 54**2 * np.tan(np.pi / 68)
        self.assertAlmostEqual(top_area, 1260 * 328 - opening, delta=0.03)

    def test_mallet_and_sleeve_dimensions(self):
        putter = self.model.GetPrimAtPath("/World/Objects/putter")
        grip = np.asarray(putter.GetChild("grip").GetAttribute("points").Get(), float) * 1000
        np.testing.assert_allclose(grip.min(0), [-14, -16, 350], atol=2e-5)
        np.testing.assert_allclose(grip.max(0), [14, 12, 725], atol=2e-5)
        for z in (350, 725):
            ring = grip[np.isclose(grip[:, 2], z), :2]
            front = ring[np.isclose(ring[:, 1], 12)]
            np.testing.assert_allclose(np.sort(front[:, 0]), [-11, 11], atol=2e-5)
            back = ring[ring[:, 1] <= -2]
            self.assertGreaterEqual(len(back), 23)
            np.testing.assert_allclose(np.linalg.norm(back - [0, -2], axis=1), 14, atol=2e-5)
            np.testing.assert_allclose(v.paddle_distance(ring), 0, atol=2e-5)
        face = np.asarray(putter.GetChild("face").GetAttribute("points").Get(), float) * 1000
        face = v.ADDRESS.apply(face)
        np.testing.assert_allclose(face.min(axis=0), [-18, -48, 2], atol=2e-6)
        np.testing.assert_allclose(face.max(axis=0), [-15, 48, 26], atol=2e-6)
        head = np.asarray(putter.GetChild("head").GetAttribute("points").Get(), float) * 1000
        head = v.ADDRESS.apply(head)
        self.assertAlmostEqual(head[:, 0].min(), -15, places=5)

    def test_sightline_runs_down_the_flat(self):
        mesh = self.model.GetPrimAtPath("/World/Objects/putter/grip")
        indices = np.asarray(mesh.GetAttribute("faceVertexIndices").Get())
        points = np.asarray(mesh.GetAttribute("points").Get())[indices]
        uv = np.asarray(mesh.GetAttribute("primvars:st").Get())
        front = np.isclose(points[:, 1], 0.012)
        u = np.unique(uv[front, 0])
        self.assertEqual(len(u), 2)
        self.assertAlmostEqual(u.mean(), 0.5)
        for x in (-0.011, 0.011):
            edge = uv[front & np.isclose(points[:, 0], x)]
            np.testing.assert_array_equal(np.unique(edge[:, 1]), [0, 1])
            self.assertEqual(np.ptp(edge[:, 0]), 0)
        path = v.MODELS.parent / "textures" / "putt_golf_ball_rubber.png"
        with Image.open(path) as image:
            strip = np.asarray(image)[image.height // 10 : -image.height // 10]
            self.assertGreater(strip[:, image.width // 2, :3].min(), 200)
