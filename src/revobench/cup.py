"""Pick up the cup, turn it over the low branch and verify support after release."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

# Right thumb and four fingers in the calibrated grasp.
# fmt: off
GRIP = np.array([
    1.0319611, 0.1352714, 0.8361662, 1.4834999, 0.4937911,
    0.1341868, 1.1092977, 0.6508801, 1.0052863,
    0.2140353, 1.2634463, 0.7422512, 0.8401358,
    0.26179, 1.2291124, 0.7894527, 0.9215776,
    0.1745, 1.1636394, 0.6188038, 1.2886512,
])
# fmt: on


def pose(state):
    p = state.astype(float)
    return p[:3], Rotation.from_quat(p[3:])


def reach(sim, q, point, rotation):
    hand = sim.palms(q)[1]
    turn = rotation * Rotation.from_matrix(hand[:3, :3]).inv()
    return sim.shift(q, [[0, 0, 0], point - hand[:3, 3]], [[0, 0, 0], turn.as_rotvec()])


def follow(sim, keys, ticks, label):
    curve = PchipInterpolator(np.linspace(0, 1, len(keys)), keys)
    t = np.arange(1, ticks + 1) / ticks
    for q in curve(t**3 * (10 + t * (6 * t - 15))):
        yield sim.step(q, label)


class Cup:
    actions = ("Hang Cup",)
    target = "cup_forest_green"

    def __init__(self, sim):
        self.sim = sim
        self.palm_id = sim.meta.link_names.index("right_hand_base_link")
        self.cup = sim.view.create_rigid_body_view("/cup")
        self.rack = sim.view.create_rigid_body_view("/rack")
        self.objects = sim.stage.GetPrimAtPath("/World/Objects")
        for body in (sim.hand, self.cup):
            material = body.get_material_properties()
            material[..., :2] = [1, 0.9]
            material[..., 2] = np.minimum(material[..., 2], 0)  # Keep compliant pads.
            body.set_material_properties(material, np.array([0], np.int32))
        hands = [n for n in sim.meta.link_names if n.startswith(("right_", "left_"))]
        self.contacts = sim.view.create_rigid_contact_view(
            "/cup", ["/rack", *(f"{BODY}/{n}" for n in hands)]
        )
        self.segments = [
            [1 + hands.index(f"right_{finger}_{part}_Link") for part in ("MCP", "PIP", "DIP")]
            for finger in ("thumb", "index", "middle", "ring", "little")
        ]

    def show(self):
        show_pose(self.objects.GetChild("cup_holder"), self.rack.get_transforms()[0])
        show_pose(self.objects.GetChild(self.target), self.cup.get_transforms()[0])

    def forces(self):
        return np.linalg.norm(self.contacts.get_contact_force_matrix(STEP)[0], axis=1)

    def palm(self):
        return pose(self.sim.hand.get_link_transforms()[0, self.palm_id])

    def branch(self):
        # Tip and axis fitted to the rack mesh, in metres in the rack frame.
        p, r = pose(self.rack.get_transforms()[0])
        return p + r.apply([-0.00051701, 0.12682809, 0.29992434]), r.apply(
            [-0.00622026, 0.90406176, 0.42735658]
        )

    def motion(self, goal, rotation):
        # Remeasure the cup-to-palm offset after each phase to allow for slip.
        cup, current = pose(self.cup.get_transforms()[0])
        palm, hand = self.palm()
        turn = (rotation * current.inv()).as_rotvec()
        keys = [self.sim.target]
        for t in np.arange(1, 31) / 30:
            delta = Rotation.from_rotvec(t * turn)
            target = cup + (goal - cup) * t + delta.apply(palm - cup)
            q = reach(self.sim, keys[-1], target, delta * hand)
            if np.max(abs(q - keys[-1])) > 0.25:
                raise RuntimeError("Unreachable cup pose")
            keys.append(q)
        return keys

    def carry(self, goal, rotation, ticks, label):
        for step in follow(self.sim, self.motion(goal, rotation), ticks, label):
            if self.cup.get_transforms()[0, 2] < self.start[2] + 0.06:
                raise RuntimeError("Cup slipped")
            yield step

    def capture(self):
        tip, _ = self.branch()
        cup, r = pose(self.cup.get_transforms()[0])
        local = r.inv().apply(tip - cup)
        return np.linalg.norm(local[:2]), local[2], self.forces()[0]

    def check_rack(self):
        if np.linalg.norm(self.rack.get_transforms()[0, :3] - self.stand) > 0.015:
            raise RuntimeError("Rack displaced")

    def seat(self, tip, axis):
        # Advance until the rack actually bears load inside the cup.
        goal = tip + axis * 0.024 + [0, -0.012, -0.016]
        path = self.motion(goal, pose(self.cup.get_transforms()[0])[1])
        curve = PchipInterpolator(np.linspace(0, 1, len(path)), path)
        for t in np.arange(1, 361) / 360:
            yield self.sim.step(curve(t), "Inserting")
            self.check_rack()
            if self.cup.get_transforms()[0, 2] < self.start[2] + 0.1:
                raise RuntimeError("Cup slipped")
            radius, height, support = self.capture()
            if radius < 0.028 and 0.015 < height < 0.06 and support > 0.4:
                break
        else:
            raise RuntimeError("Missed branch")

        # Rest the cup wall against the branch ahead of opening the fingers.
        rack, frame = pose(self.rack.get_transforms()[0])
        point = rack + frame.apply([0.01064144, 0.18501265, 0.26392356])
        rotation = frame * Rotation.from_matrix(
            [
                [0.87091698, -0.47629717, -0.12101494],
                [-0.02176007, 0.20863312, -0.97775187],
                [0.49094817, 0.854174, 0.17133787],
            ]
        )
        for step in self.carry(point, rotation, 120, "Seating cup"):
            self.check_rack()
            yield step
        radius, height, support = self.capture()
        if radius > 0.048 or not 0.015 < height < 0.115 or support < 0.3:
            raise RuntimeError("Cup not supported")

    def verify(self):
        # Allow 3 s to settle, then measure support at 20 Hz for 5 s.
        points, axes = [], []
        for tick in range(480):
            yield self.sim.step(self.sim.target, "Checking support")
            if tick < 180 or tick % 3:
                continue
            p, r = pose(self.cup.get_transforms()[0])
            radius, height, support = self.capture()
            if (
                support <= 0.4
                or self.forces()[1:].sum() >= 0.1
                or not 0.005 < height < 0.115
                or radius >= 0.045
                or p[2] - self.start[2] <= 0.12
            ):
                raise RuntimeError("Cup lost support")
            points.append(p)
            axes.append(r.as_matrix()[:, 2])
        mean = np.mean(axes, axis=0)
        mean /= np.linalg.norm(mean)
        excursion = np.min(axes @ mean)
        if np.linalg.norm(np.ptp(points, axis=0)) >= 0.005 or excursion <= np.cos(np.deg2rad(5)):
            raise RuntimeError("Cup still moving")

    def run(self, sim, index):
        yield from sim.move(sim.home, 45, "Settling")
        self.start, _ = pose(self.cup.get_transforms()[0])
        self.stand, _ = pose(self.rack.get_transforms()[0])
        point = self.start + [0.07406887, -0.1146632, 0.0649489]
        rotation = Rotation.from_matrix(
            [
                [-0.98819552, 0.00466286, -0.15312697],
                [-0.15313886, -0.00230803, 0.98820198],
                [0.00425442, 0.99998647, 0.00299485],
            ]
        )
        seed = sim.home.copy()
        seed[1, :7] = [
            1.6992935,
            -1.5988346,
            -1.4553479,
            -1.4398534,
            0.0410377,
            -0.2597332,
            -0.0344721,
        ]
        seed[1, 7:] = [1.0319611, 0.1352714, 0.6861662, 1.4834899, 0.3437911, *([0] * 16)]
        approach = reach(sim, seed, point + [0.12, 0, 0.06], rotation)
        opened = reach(sim, seed, point, rotation)
        yield from sim.move(approach, 100, "Reaching")
        yield from sim.move(opened, 140, "Approaching")
        shaped = opened.copy()
        shaped[1, 12:] = GRIP[5:]
        shaped[1, 12:].reshape(4, 4)[:, 1:] -= 0.15
        yield from sim.move(shaped, 160, "Wrapping fingers")
        closed = opened.copy()
        closed[1, 7:] = np.clip(GRIP, *sim.bounds[1, 7:].T)
        yield from sim.move(closed, 120, "Grasping")
        lift = reach(sim, closed, point + [0, 0, 0.18], rotation)
        yield from sim.move(lift, 200, "Lifting")
        contacts = self.forces()[self.segments].sum(axis=1)
        cup, r = pose(self.cup.get_transforms()[0])
        if cup[2] - self.start[2] < 0.13 or contacts[0] < 0.15 or max(contacts[1:]) < 0.15:
            raise RuntimeError("Grip missed")

        workspace = np.array([0.22, 0.56, 1.2])
        yield from self.carry(workspace, r, 340, "Moving clear")
        tip, axis = self.branch()
        axis /= np.linalg.norm(axis)
        cup, r = pose(self.cup.get_transforms()[0])
        turn = Rotation.align_vectors([-axis], [r.as_matrix()[:, 2]])[0]
        # Roll halfway toward a palm-up grasp while keeping the wrist within limits.
        radial = turn.apply(self.palm()[0] - cup)
        radial -= axis * (radial @ axis)
        down = np.array([0, 0, -1.0]) + axis * axis[2]
        roll = np.arctan2(-axis @ np.cross(radial, down), radial @ down)
        target = Rotation.from_rotvec(-axis * roll * 0.5) * turn * r
        yield from self.carry(workspace, target, 420, "Turning cup")
        _, alignment = pose(self.cup.get_transforms()[0])
        yield from self.carry(tip + axis * 0.165, alignment, 180, "Aligning")
        yield from self.seat(tip, axis)
        for delta in ([0.1, 0, -0.06], [0.16, 0, 0]):
            hand, r = self.palm()
            keys = [sim.target]
            for t in np.arange(1, 41) / 40:
                q = reach(sim, keys[-1], hand + np.array(delta) * t, r)
                u = min(t / 0.19, 1)
                q[1, 7:] = sim.target[1, 7:] * (1 - u * u * (3 - 2 * u))
                keys.append(q)
            yield from follow(sim, keys, 180, "Withdrawing")
        if self.forces()[1:].sum() >= 0.1:
            raise RuntimeError("Hand still touching cup")
        yield from self.verify()
