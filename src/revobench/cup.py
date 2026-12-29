"""Pick up the cup, turn it over the low branch and verify support after release."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

# Oppose the thumb and the four distal pads around the tapered cup.
# fmt: off
GRIP = np.array([
    1.2366, 0.3295, -0.0490, 1.3254, 0.4693,
    -0.0234, 0.5555, 0.4619, 0.8417,
    -0.0230, 0.7272, 0.4391, 0.8150,
    -0.0237, 0.7141, 0.4115, 0.8282,
    -0.0372, 0.6963, 0.0160, 1.3445,
])
# fmt: on


def pose(state):
    p = state.astype(float)
    return p[:3], Rotation.from_quat(p[3:])


def reach(sim, q, point, rotation):
    hand = sim.palms(q)[1]
    turn = rotation * Rotation.from_matrix(hand[:3, :3]).inv()
    return sim.shift(q, [[0, 0, 0], point - hand[:3, 3]], [[0, 0, 0], turn.as_rotvec()])


class Cup:
    actions = ("Hang Cup",)
    target = "cup_forest_green"

    def __init__(self, sim):
        self.sim = sim
        self.palm_id = sim.meta.link_names.index("right_hand_base_link")
        self.cup = sim.view.create_rigid_body_view("/cup")
        self.rack = sim.view.create_rigid_body_view("/rack")
        self.objects = sim.stage.GetPrimAtPath("/World/Objects")
        hands = [n for n in sim.meta.link_names if n.startswith(("right_", "left_"))]
        self.contacts = sim.view.create_rigid_contact_view(
            "/cup", ["/rack", *(f"{BODY}/{n}" for n in hands)]
        )
        self.tips = [
            1 + hands.index(f"right_{finger}_DIP_Link")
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

    def carry(self, tip, axis):
        # Turn the rim toward the peg while keeping the thumb above the little
        # finger. Share the roll between the shoulder and wrist, palm down.
        cup, current = pose(self.cup.get_transforms()[0])
        palm, hand = self.palm()
        align = Rotation.align_vectors([-axis], [current.as_matrix()[:, 2]])[0]
        radial = align.apply(palm - cup)
        radial -= axis * (radial @ axis)
        down = np.array([0, 0, -1.0]) + axis * axis[2]
        roll = np.arctan2(-axis @ np.cross(radial, down), radial @ down)
        turn = (Rotation.from_rotvec(-axis * roll * 0.5) * align).as_rotvec()

        # A cubic leaves the table vertically and curves into the feed line.
        # Its control points shape the arc without stopping at either one.
        entry = tip + axis * 0.165 + [0, 0, 0.005]
        rise = cup + [0, 0, 0.16]
        bend = entry + [0.055, 0.025, 0.006]
        keys = [self.sim.target]
        for t in np.arange(1, 61) / 60:
            u = 1 - t
            center = u**3 * cup + 3 * u * t * (u * rise + t * bend) + t**3 * entry
            delta = Rotation.from_rotvec(t**2 * (3 - 2 * t) * turn)
            target = center + delta.apply(palm - cup)
            # Bias the redundant shoulder rotation to clear the torso. Solve
            # back to the same palm pose before commanding the arm.
            seed = keys[-1].copy()
            seed[1, 2] += 0.026
            q = reach(self.sim, seed, target, delta * hand)
            if np.max(abs(q - keys[-1])) > 0.25:
                raise RuntimeError("Unreachable cup pose")
            keys.append(q)
        curve = PchipInterpolator(np.linspace(0, 1, len(keys)), keys)
        ticks = 216
        t = np.arange(1, ticks + 1) / ticks
        for tick, q in enumerate(curve(t * t * (3 - 2 * t)), 1):
            yield self.sim.step(q, "Carrying cup")
            if tick >= ticks // 2 and self.cup.get_transforms()[0, 2] < self.start[2] + 0.13:
                raise RuntimeError("Cup slipped")
            if tick == ticks // 2 and min(self.forces()[self.tips]) < 0.15:
                raise RuntimeError("Grip missed")

    def capture(self):
        tip, _ = self.branch()
        cup, r = pose(self.cup.get_transforms()[0])
        local = r.inv().apply(tip - cup)
        return np.linalg.norm(local[:2]), local[2], self.forces()[0]

    def check_rack(self):
        if np.linalg.norm(self.rack.get_transforms()[0, :3] - self.stand) > 0.015:
            raise RuntimeError("Rack displaced")

    def insert(self, tip, axis):
        # Feed the branch under the rim, then lower the cup if it is still clear.
        goal = tip + axis * 0.038 + [0, 0, -0.028]
        delta = goal - self.cup.get_transforms()[0, :3]
        yield from self.sim.translate([[0, 0, 0], delta], 124, "Inserting")
        yield from self.sim.translate([[0, 0, 0], [0, 0, -0.026]], 74, "Lowering onto branch")

    def seat(self, tip, axis):
        for step in self.insert(tip, axis):
            yield step
            self.check_rack()
            if self.cup.get_transforms()[0, 2] < self.start[2] + 0.1:
                raise RuntimeError("Cup slipped")
            radius, height, support = self.capture()
            if radius < 0.028 and 0.015 < height < 0.06 and support > 0.4:
                break
        else:
            raise RuntimeError("Missed branch")

        # Rest the cup wall against the branch ahead of opening the fingers.
        yield from self.sim.translate([[0, 0, 0], [0, 0, -0.0025]], 28, "Seating cup")
        yield from self.sim.move(self.sim.target, 12, "Seating cup")
        self.check_rack()
        radius, height, support = self.capture()
        if radius > 0.048 or not 0.015 < height < 0.115 or support < 0.3:
            raise RuntimeError("Cup not supported")

    def check_closure(self):
        # A force on the palm or a proximal link can push the cup away
        # before the opposing pads reach it. Check throughout closure.
        cup = self.cup.get_transforms()[0, :3]
        if np.linalg.norm(cup[:2] - self.start[:2]) >= 0.0005:
            raise RuntimeError("Cup slid during grasp")
        loads = self.forces()
        tips = loads[self.tips]
        if np.delete(loads, [0, *self.tips]).sum() > 0 or tips[0] >= 6:
            raise RuntimeError("Excessive cup grasp force")

    def verify(self):
        # The hand is already clear. Check support on every tick for 2.75 s.
        points, axes = [], []
        for _ in range(165):
            yield self.sim.step(self.sim.target, "Checking support")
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
        yield from sim.move(sim.home, 15, "Settling")
        self.start, _ = pose(self.cup.get_transforms()[0])
        self.stand, _ = pose(self.rack.get_transforms()[0])
        point = self.start + [0.089, -0.107, 0.0637]
        rotation = Rotation.from_euler("y", -0.03) * Rotation.from_matrix(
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
        seed[1, 7:12] = GRIP[:5]
        seed[1, 8] -= 0.165
        seed[1, 12:] = 0
        approach = reach(sim, seed, point + [0.12, 0, 0.06], rotation)
        # Cross above the tray rim, then wrap as the palm descends. The
        # extended little finger would otherwise sweep through the divider.
        above = reach(sim, seed, point + [0, 0, 0.042], rotation)
        opened = reach(sim, seed, point, rotation)
        shaped = opened.copy()
        shaped[1, 12:] = GRIP[5:]
        shaped[1, 12:].reshape(4, 4)[:, 1:] -= [0.1, 0.06, 0.08]
        closed = opened.copy()
        closed[1, 7:] = np.clip(GRIP, *sim.bounds[1, 7:].T)
        for goal, ticks, label in (
            (approach, 52, "Reaching"),
            (above, 60, "Approaching"),
            (shaped, 70, "Wrapping fingers"),
            (closed, 58, "Grasping"),
        ):
            for step in sim.move(goal, ticks, label):
                self.check_closure()
                yield step
        tip, axis = self.branch()
        # Approach almost horizontally, with the lip just above the base.
        # Following the full downward pitch of the peg inverts the wrist.
        axis[2] = -0.102
        axis /= np.linalg.norm(axis)
        yield from self.carry(tip, axis)
        yield from self.seat(tip, axis)
        # Back the thumb away before extending the fingers. Clear the cup
        # toward the torso before sweeping the open hand out to the side.
        release = sim.target.copy()
        release[1, 7:] = shaped[1, 7:]
        release[1, 8] -= 0.20
        release[1, 10] -= 0.16
        yield from sim.move(release, 44, "Opening grip")
        release[1, 12:] = 0
        yield from sim.move(release, 46, "Opening grip")
        yield from sim.translate([[0, 0, 0], [0.055, -0.105, 0]], 62, "Withdrawing")
        clear = sim.shift(sim.target, [[0, 0, 0], [0.19, 0, -0.03]])
        clear[1, 7:] = 0
        yield from sim.move(clear, 75, "Withdrawing")
        if self.forces()[1:].sum() >= 0.1:
            raise RuntimeError("Hand still touching cup")
        yield from self.verify()
