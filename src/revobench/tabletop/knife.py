"""Two-hand manipulation of the articulated DexVerse utility knife using Public PhysX."""

from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ..motion import joint_spline
from .safety import reporting_links, require, verify_motion
from .verify_knife import check

ORIGIN = np.array([0.0, 0.60, 0.8225])
FINGERS = ("thumb", "index", "middle", "ring", "little", "palm")
SIDES = ("left", "right")
SHAPES = {
    "P_b50dda85e3d7f1b6": "housing",
    "P_e147c90da493de25": "blade",
    "P_f72fdaf3d5ea1225": "button",
    "P_a8d271f70903ea25": "spring",
}

# Wrist and hand configurations, in Public joint_names order (radians).
# The support thumb rests on the heel. The two index pads oppose each other
# across the case. The right middle finger curls into the same side as the index.
SUPPORT = np.array(
    [
        1.0676759012,
        -1.399706188,
        -0.8398521462,
        -1.2032768585,
        0.1776572852,
        0.5691516601,
        0.0677702252,
        1.4206680483,
        0.5674552165,
        0.2798510051,
        -0.0333557148,
        -0.0209112081,
        -0.1645000035,
        0.9201254276,
        0.03,
        -0.04,
        -0.3138154853,
        1.1809616808,
        0.8265991941,
        -0.04,
        -0.2556905875,
        1.4464182287,
        0.7674784534,
        -0.0399999999,
        -0.1832411019,
        1.4999999948,
        1.0630065816,
        -0.0399999912,
    ]
)
GRIP = np.array(
    [
        0.7745881676,
        -1.8537397139,
        -1.2163927196,
        -0.6497622389,
        0.0095024283,
        0.9943625398,
        0.5389939531,
        1.9049998379,
        1.0357592457,
        0.1732537769,
        0.0479696539,
        -0.1030420179,
        -0.0967006458,
        1.2459387678,
        0.1605150619,
        -0.0334907869,
        -0.1816048784,
        1.4094841972,
        0.3569864986,
        -0.0855998813,
        -0.2151065003,
        1.3096489655,
        0.7489877904,
        0.0757665571,
        -0.173982899,
        1.086469508,
        1.1964601372,
        0.3188035819,
    ]
)
CLEAR_ARM = np.array(
    [
        [
            1.0679036222,
            -1.1686851003,
            -0.9288786325,
            -1.5329551864,
            0.1338009851,
            0.7302515588,
            -0.119692199,
        ],
        [
            1.1509356318,
            -1.6652834516,
            -1.2286842719,
            -1.5210053896,
            0.0927237468,
            1.0411998034,
            0.5730886016,
        ],
    ]
)
HOVER_ARM = np.array(
    [
        [
            1.0659544315,
            -1.3233436292,
            -0.8569051825,
            -1.3934127128,
            0.1675149048,
            0.7023754166,
            -0.0020300045,
        ],
        [
            0.8506144479,
            -1.8278400533,
            -1.2344827794,
            -0.9069841956,
            0.033302377,
            1.0411998034,
            0.5948116003,
        ],
    ]
)
ALIGN_RIGHT = np.array(
    [
        0.7805434543,
        -1.8451735644,
        -1.2201908506,
        -0.6982389708,
        0.0108478429,
        1.0355984589,
        0.5439382136,
    ]
)
THUMB = np.array(
    [
        [1.9049998379, 1.0357592457, 0.1732537769, 0.0479696539, -0.1030420179],
        [1.8690772575, 1.082486763, 0.311636637, -0.1173011476, -0.1336492003],
        [1.8334653914, 1.0889101436, 0.3868011916, -0.2035663512, -0.1449999815],
        [1.7933246849, 1.062566924, 0.4309307181, -0.2412410124, -0.1449999815],
        [1.7430525493, 1.0120763019, 0.4655310511, -0.2467999613, -0.1449999815],
        [1.681227782, 0.9466368564, 0.5031402605, -0.2467999613, -0.1449999815],
        [1.609650741, 0.8755242678, 0.5490383299, -0.2467999613, -0.1429142898],
        [1.5323835196, 0.8075890371, 0.6029568354, -0.2445676345, -0.1420896907],
        [1.4547901213, 0.7507542065, 0.660788624, -0.2427125891, -0.1428172507],
        [1.3825766344, 0.7115130785, 0.7162974919, -0.2400405191, -0.1445149165],
        [1.320831407, 0.6944269364, 0.7628278634, -0.2333707959, -0.1449999815],
        [1.2730652213, 0.7016227635, 0.7950144688, -0.2195705157, -0.1449999815],
        [1.240251469, 0.7322909635, 0.8104920235, -0.1967662777, -0.1449999815],
        [1.2198663254, 0.7821830799, 0.8116049059, -0.1655559606, -0.1449999815],
        [1.2049289246, 0.8431095162, 0.8071168364, -0.1302205001, -0.1431082965],
        [1.1830415339, 0.9024372554, 0.8139205557, -0.0999356662, -0.1424777268],
        [1.1354297291, 0.9425875801, 0.8587475032, -0.0899838401, -0.1449999815],
    ]
)

# Additional index and middle flexion when loading the handle and changing
# direction. No command in this skill addresses the knife articulation.
CLOSE = np.array([0, 0.008, 0, -0.006, 0.038, 0.026, -0.032, -0.032])
SQUEEZE = np.array([0, 0.020, 0, -0.010, 0, 0.0252, 0, -0.056])
PUSH = np.array([0.01, 0.020, -0.027, -0.015])
PULL = np.array([0.01, 0.05, -0.061, -0.019])


def plan(robot):
    """Fixed-start demonstration using Public's two-arm and joint spline interface."""
    grip = np.stack([SUPPORT, GRIP])
    grip[1, (7, 9)] -= [0.007, 0.141]
    hover = grip.copy()
    hover[:, :7] = HOVER_ARM
    blend = np.array([[0.80], [0.89]])
    hover[:, 7:] = blend * grip[:, 7:] + (1 - blend) * robot.home[:, 7:]
    ready = hover.copy()
    ready[:, :7] = CLEAR_ARM
    ready[:, 7:] = 0.55 * hover[:, 7:] + 0.45 * robot.home[:, 7:]
    align = grip.copy()
    align[1, :7] = ALIGN_RIGHT
    press = np.stack([SUPPORT, GRIP])
    arc = CubicSpline(np.linspace(0, 1, len(THUMB)), THUMB)
    frames = []

    def add(label, path):
        frames.extend((label, q.copy()) for q in path)

    def move(label, *via):
        add(label, joint_spline(frames[-1][1], *via))

    def hold(label, count):
        add(label, [frames[-1][1]] * count)

    def sweep(label, ticks, reverse):
        # Move the five thumb joints along the button. The palm stays in
        # place and the index and middle flex independently to resist roll.
        t = np.arange(1, ticks + 1) / ticks
        u = t**3 * (10 + t * (6 * t - 15))
        path = np.repeat(press[None], ticks, axis=0)
        path[:, 1, 7:12] = gaussian_filter1d(
            arc(1 - u if reverse else u), sigma=2.3, axis=0, mode="nearest"
        )
        grip_load = np.sin(np.pi * t) ** 2
        path[:, 1, 12:20] += (2.3 if reverse else 0.48) * grip_load[:, None] * SQUEEZE
        # The return loads the middle fingertip earlier than the push.
        roll = np.sin(np.pi * (1 - t) ** (1.32 if reverse else 1.28)) ** 2
        path[:, 1, 16:20] += roll[:, None] * (PULL if reverse else PUSH)
        add(label, path)

    # A short lead lets the left hand establish its brace before the grip closes.
    left = joint_spline(robot.home[0], (67, ready[0]), (43, hover[0]))
    right = np.vstack(
        [
            np.tile(robot.home[1], (12, 1)),
            joint_spline(robot.home[1], (55, ready[1]), (43, hover[1])),
        ]
    )
    add("Reach", np.stack([left, right], axis=1))
    move("Support", (34, align))
    move("Grip", (25, grip))
    hold("Check grip", 8)
    move("Press", (25, press))
    hold("Load thumb", 10)
    sweep("Extend", 85, False)
    hold("Inspect", 19)
    sweep("Retract", 82, True)
    hold("Seat", 11)
    move("Thumb off", (26, grip))
    move("Open", (24, align))
    move("Release", (34, hover))
    move("Withdraw", (42, ready), (63, robot.home))
    hold("Settle", 33)

    # Blend in the final fingertip preload across the approach and lift it
    # off during release. Use named phase boundaries, not physics readbacks.
    labels = [name for name, _ in frames]
    start = labels.index("Support") - 12
    end = labels.index("Withdraw") - 3
    commands = np.stack([q for _, q in frames])
    ticks = np.arange(len(commands))
    t = np.clip(np.minimum((ticks - start) / 59, (end - ticks) / 52), 0.0, 1.0)
    commands[:, 1, 12:20] += (t**3 * (10 + t * (6 * t - 15)))[:, None] * CLOSE
    # Keep the index engaged while unloading the thumb, then uncurl it
    # together with the middle finger before the wrist moves away.
    onset = labels.index("Seat") - 20
    off = labels.index("Release") - 5
    v = np.clip(np.minimum((ticks - onset) / 23, (off - ticks) / 20), 0.0, 1.0)
    commands[:, 1, 12:20] += (v**3 * (10 + v * (6 * v - 15)))[:, None] * np.array(
        [0, 0.016, 0, -0.008, 0, 0.02, 0, -0.04]
    )
    require(
        np.isfinite(commands).all()
        and np.all(commands >= robot.bounds[:, :, 0])
        and np.all(commands <= robot.bounds[:, :, 1]),
        "Joint range",
    )
    return list(zip(labels, commands.reshape(len(frames), -1), strict=True))


@lru_cache(maxsize=512)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    body = str(PhysicsSchemaTools.intToSdfPath(actor)).split("/")[-1]
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    if body in ("E_body_1", "E_link_blade_2"):
        return (
            (SHAPES[path.split("/")[-1]], "knife" if body == "E_body_1" else "slider"),
            None,
            False,
        )
    if body == "Table":
        return ("desk",), None, False
    if body.startswith(("left_", "right_")):
        side, zone, *_ = body.split("_")
        finger = zone if zone in FINGERS else "palm"
        pad = "_DIP_rubber_link/" in path
        return (
            (body, side + "_" + finger, side),
            (SIDES.index(side), FINGERS.index(finger)),
            pad,
        )
    return (body,), None, False


class Knife:
    robot = "tabletop_revotron"
    actions = ("Extend and Retract",)
    target = "Grip + slider"

    def __init__(self, robot):
        robot.set_hand_friction(0.95, 0.85)
        self.robot = robot
        self.tool = robot.view.create_articulation_view("/tool/E_body_1")
        require(
            self.tool.count == 1
            and tuple(self.tool.shared_metatype.link_names)
            == (
                "E_body_1",
                "E_link_blade_2",
            ),
            "Unexpected tool bodies",
        )
        self.ids = {"knife": 0, "slider": 1}
        self.objs = [robot.stage.GetPrimAtPath("/World/Objects/" + k) for k in self.ids]
        limits = self.tool.get_dof_limits()[0, 0]
        require(np.allclose(limits, [0, 0.08]), "Unexpected rail limits")
        self.travel = round(float(limits[1]) * 1000, 3)
        self.masses_kg = self.tool.get_masses()[0].tolist()
        self.plan = plan(robot)
        self.result = None
        self.frames = []
        self.peak = np.zeros((2, 6))
        self.pair_depth = defaultdict(float)
        self.max_elbow = 0.0
        self.report_count = 0
        self.elbows = [robot.meta.link_names.index("Link4_" + s) for s in "LR"]
        self.robot_links = reporting_links(robot)
        self.thumb_link = robot.meta.link_names.index("right_thumb_DIP_Link")
        self.palm_link = robot.meta.link_names.index("right_hand_base_link")
        self.read()

    def read(self):
        self.poses = self.tool.get_link_transforms()[0].copy()

    def show(self):
        from ..physics import show_pose

        for prim, pose in zip(self.objs, self.poses):
            show_pose(prim, pose)

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1

    def sample(self):
        from ..physics import STEP

        row = self.row
        # Sample after every fetch_results(), including the eighth substep.
        self.links = self.robot.hand.get_link_transforms()[0]
        elbow = float(self.links[self.elbows, 2].max())
        require(np.isfinite(elbow), "Invalid elbow pose")
        self.max_elbow = max(self.max_elbow, elbow)
        row.elbow = max(row.elbow, elbow)
        heads, data = self.robot.sim.get_contact_report()
        self.report_count += 1
        for h in heads:
            if not h.num_contact_data:
                continue
            a, ha, pa = decode(h.actor0, h.collider0)
            b, hb, pb = decode(h.actor1, h.collider1)
            if hb is not None and ha is None:
                a, b, ha, hb, pa, pb = b, a, hb, ha, pb, pa
            tag = "soft" if pa or pb else "rigid"
            total = 0.0
            for ci in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = data[ci]
                imp = c.impulse
                n = c.normal
                f = abs(imp[0] * n[0] + imp[1] * n[1] + imp[2] * n[2]) / STEP
                dep = -1000 * c.separation
                require(np.isfinite(f) and np.isfinite(dep), "Invalid PhysX report")
                if f < 1e-6 and dep <= 0:
                    continue
                key = (a[0], b[0], tag)
                self.pair_depth[key] = max(self.pair_depth[key], dep)
                total += f / 8
                if a[0] in self.robot_links or b[0] in self.robot_links:
                    row.contacts.append(
                        (
                            self.part,
                            a[0],
                            b[0],
                            tag,
                            f,
                            dep,
                            *((np.array(c.position) - ORIGIN) * 1000),
                        )
                    )
            if not total:
                continue
            for x in a:
                for y in b:
                    row.forces[x, y] += total
            if ha is not None and hb is None:
                row.loads[ha] += total
                if pa:
                    row.pads[a[1], b[0]] += total

    def step(self):
        lab, q = self.plan[len(self.frames)]
        self.part = 0
        row = self.row = SimpleNamespace(
            label=lab,
            elbow=0.0,
            contacts=[],
            loads=np.zeros((2, 6)),
            pads=defaultdict(float),
            forces=defaultdict(float),
        )
        self.robot.step(q.reshape(2, 28), lab)
        self.sample()
        self.read()
        row.p = {n: (self.poses[i, :3] - ORIGIN) * 1000 for n, i in self.ids.items()}
        rot = Rotation.from_quat(self.poses[:, 3:]).as_matrix()
        row.r = {n: rot[i] for n, i in self.ids.items()}
        row.joints = {"travel": float(self.tool.get_dof_positions()[0, 0]) * 1000}
        tip = self.links[self.thumb_link, :3]
        palm = self.links[self.palm_link]
        row.thumb_y = float((rot[0].T @ ((tip - ORIGIN) * 1000 - row.p["knife"]))[1])
        row.thumb_in_palm = Rotation.from_quat(palm[3:]).inv().apply(tip - palm[:3]) * 1000
        row.palm_in_case = rot[0].T @ ((palm[:3] - ORIGIN) * 1000 - row.p["knife"])
        self.frames.append(row)
        self.peak = np.maximum(self.peak, row.loads)
        return row

    def verify(self):
        if len(self.frames) != len(self.plan) or self.report_count != 8 * len(self.frames):
            raise RuntimeError("Incomplete run")
        motion = verify_motion(self.max_elbow, self.pair_depth, self.robot_links)
        require(
            np.allclose(self.masses_kg, [0.12439, 0.01561], atol=0.00001, rtol=0),
            "Runtime knife mass does not match calibration",
        )
        return {**check(self.frames, self.travel), "safety": motion}

    def run(self, sim, index):
        if sim is not self.robot or index != 0 or self.frames:
            raise RuntimeError("Reset the scene first")
        for _ in self.plan:
            row = self.step()
            yield row.label
        self.result = self.verify()
