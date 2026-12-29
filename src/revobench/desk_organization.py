"""Clear the desk, dock the electronics and press the lamp's mechanical switch."""

from itertools import chain

import numpy as np
from pxr import Gf
from scipy.spatial.transform import Rotation as R

from .desk_tidy import DeskTidy
from .physics import BODY, INDEX_PADS, INDEX_POSE, STEP, show_pose

_STILL = [0, 0, 0]


class DeskOrganization(DeskTidy):
    actions = ("Paper 1", "Paper 2", "Phone", "Headphones", "Light Off")

    targets = ("paper_ball_2", "paper_ball_1", "smartphone", "over_ear_headphones", "switch_key")

    def __init__(self, sim):
        super().__init__(sim)
        self.key = sim.view.create_rigid_body_view("/switch_key")
        self.key_cap = sim.stage.GetPrimAtPath("/World/Objects/switch_key")
        self.glow = self.objects[4].GetChild("Glow").GetAttribute("inputs:intensity")
        bulb = sim.stage.GetPrimAtPath(
            "/World/Objects/led_light_bulb/Model/Visual/_materials/Mat_BulbOpal/Principled_BSDF"
        )
        self.emission = bulb.GetAttribute("inputs:emissiveColor")
        self.finger = sim.view.create_rigid_contact_view(
            "/switch_key", [BODY + "/left_index_DIP_Link"]
        )
        self.off = False
        self.stored = {}

    def show(self):
        super().show()
        show_pose(self.key_cap, self.key.get_transforms()[0])
        if self.off:
            self.glow.Set(0.0)
            self.emission.Set(Gf.Vec3f(0))

    def run(self, sim, index):
        if index < 2:
            yield from self.paper(sim, index)
        elif index == 2:
            yield from self.phone(sim)
            self.stored[2] = self.items[2].get_transforms()[0].copy()
        elif index == 3:
            yield from self.hang(sim)
            self.stored[5] = self.items[5].get_transforms()[0].copy()
        else:
            yield from self.switch_off(sim)
        self.check(index)

    def check(self, index):
        if not all(self.in_bin(i) for i in range(min(index + 1, 2))):
            raise RuntimeError("Paper outside bin")
        # Compare to each verified, released pose, including after the light goes off.
        for step, i in ((2, 2), (3, 5)):
            if index < step:
                break
            pose = self.items[i].get_transforms()[0]
            seat = self.stored.get(i)
            if (
                seat is None
                or np.linalg.norm(pose[:3] - seat[:3]) > 0.006
                or abs(pose[3:] @ seat[3:]) < np.cos(np.deg2rad(3))
            ):
                raise RuntimeError("Device displaced")
        if index == 4 and not self.off:
            raise RuntimeError("Lamp still on")

    def paper(self, s, index):
        # Pinch near the equator with three fingertips, leaving the two
        # ulnar fingers folded above the other ball and the charger.
        q = s.home.copy()
        # fmt: off
        q[1] = [
            1.8014, -1.0209, -0.9106, -2.1395, 1.3261, 0.6736, -0.4058,
            1.5163, 1.41, 0.845, -0.19, -0.12,
            -0.082, 1.026, 0.015, 0.107,
            -0.162, 0.921, 0.652, -0.30,
            -0.19, 1.23, 1.44, 0.90,
            -0.24, 1.23, 1.44, 0.90,
        ]
        # fmt: on
        q = s.shift(q, [_STILL, self.pos(index) - [0.125, 0.365, 0.8425]])
        opened = q.copy()
        opened[1, [9, 13, 17]] -= 0.19
        yield from s.move(s.shift(opened, [_STILL, [0, 0, 0.105]]), 100, "Approach")
        yield from s.move(opened, 64, "Lower")
        grip = q.copy()
        grip[1, [9, 13, 17]] -= 0.041
        yield from s.move(grip, 38, "Grip")
        yield from s.move(grip, 14, "Steady")
        yield from s.translate([_STILL, [0, 0, 0.070]], 48, "Lift")
        high = grip.copy()
        high[1, :7] = [1.964507, -1.291237, -1.224647, -2.408899, 0.695727, 0.650733, -0.179881]
        yield from s.move(s.shift(high, [_STILL, [0, index * 0.07, 0.0]]), 78, "Lift")
        if self.pos(index)[2] < 0.963 or self.force()[index] < 0.03:
            raise RuntimeError("Paper slipped")
        goal = [0.435, 0.455, 1.055 - index * 0.0003]
        yield from s.translate([_STILL, goal - self.pos(index)], 125, "Carry")
        yield from s.move(s.target, 16, "Steady")
        if self.pos(index)[2] < 0.963 or self.force()[index] < 0.03:
            raise RuntimeError("Paper slipped")
        release = s.target.copy()
        release[1, 7:] = opened[1, 7:]
        yield from s.move(release, 34, "Release")
        yield from s.move(release, 25, "Settle")
        yield from s.translate([_STILL, [-0.04, 0.05, 0.04]], 45, "Clear")
        yield from s.move(s.home, 100 if not index else 85, "Return")

    def hang(self, s):
        pad = np.array([0.295, 0.635, 1.0617])
        q = s.home.copy()
        # fmt: off
        q[1] = [
            1.498195, -0.714144, -1.012814, -2.058972, 1.006526, 0.535557, -0.948609,
            1.42267, 1.28056, 0.45463, 0.15282, 1.08866,
            -0.00518, 0.55266, 1.5601, -0.19233,
            -0.215, 0.78138, 1.45263, -0.282,
            -0.235, 1.28, 1.45, 0.93,
            -0.285, 1.27, 1.4, 0.92,
        ]
        # fmt: on
        q = s.shift(q, [_STILL, [-0.012, -0.002, 0.002]])
        opened = q.copy()
        opened[1, [9, 13, 17]] -= 0.105
        yield from s.move(s.shift(opened, [_STILL, [0, 0, 0.080]]), 105, "Approach")
        yield from s.move(opened, 74, "Lower")
        q[1, [9, 13, 17]] += [0.087, 0.117, 0.075]
        yield from s.move(q, 55, "Grip")
        yield from s.move(q, 12, "Hold")
        start = self.items[5].get_transforms()[0].copy()
        rot = R.from_quat(start[3:])
        # Roll the headband up about the earcups while lifting them
        # clear of the mat. Keep the pads on the same side of the arch.
        pivot = start[:3] + rot.apply([0, 0, -0.146])
        offset = s.palms(q)[1, :3, 3] - pivot
        for j in range(1, 13):
            u = j / 12
            turn = R.from_euler("zx", [0, 95 * u], degrees=True)
            turn = R.from_euler("z", 45, degrees=True) * turn * R.from_euler("z", -45, degrees=True)
            delta = [-0.015 * u, 0.015 * u, 0.018 * min(1, u * 5)] + turn.apply(offset) - offset
            goal = s.shift(q, [_STILL, delta], [_STILL, turn.as_rotvec()])
            yield from s.move(goal, 15, "Lift")
        yield from s.translate([_STILL, [0, 0, 0.071]], 62, "Lift")
        yield from s.move(s.target, 8, "Hold")
        if self.pos(5)[2] < 0.9825 or self.headphone_forces()[0] < 0.1:
            raise RuntimeError("Headphones slipped")
        # Turn upright in front of the post. Angle the band across the saddle so
        # the thumb has room to uncurl and the wrist passes beside the bin.
        across = R.from_euler("xyz", [0, 0, -22], degrees=True)
        for shift, frac, orientation, ticks in (
            ([-0.04, -0.205, 0.14], 0.54, None, 90),
            ([-0.045, -0.165, 0.13], 1, None, 92),
            ([-0.005, -0.09, 0.105], 1, None, 70),
            ([-0.008, -0.035, 0.078], 1, R.from_euler("z", -12, degrees=True), 60),
            ([-0.003, -0.012, 0.042], 1, across, 60),
            ([-0.003, -0.012, 0.009], 1, across, 52),
        ):
            p = self.pos(5)
            rot = R.from_quat(self.items[5].get_transforms()[0, 3:])
            if p[2] < 0.95:
                raise RuntimeError("Headphones slipped")
            turn = R.from_rotvec(-frac * rot.as_rotvec())
            if orientation is not None:
                turn = orientation * turn
            off = s.palms(s.target)[1, :3, 3] - p
            delta = pad + shift - p + turn.apply(off) - off
            goal = s.shift(s.target, [_STILL, delta], [_STILL, turn.as_rotvec()])
            if frac == 1 and orientation is None and shift[1] < -0.1:
                # Re-centre the elbow on the way across to keep shoulder
                # travel in reserve for the withdrawal above the saddle.
                seed = goal.copy()
                seed[1, :7] = [1.414, -1.633, -1.430, -1.906, 0.945, 0.827, 0.609]
                a, b = s.palms(seed)[1], s.palms(goal)[1]
                r = R.from_matrix(b[:3, :3] @ a[:3, :3].T)
                goal = s.shift(seed, [_STILL, b[:3, 3] - a[:3, 3]], [_STILL, r.as_rotvec()])
            yield from s.move(goal, ticks, "Hang")
            yield from s.move(s.target, 8, "Check")
        yield from self.seat_headphones(s, pad)

    def seat_headphones(self, s, pad):
        # Keep the support and release checks from DeskTidy. The diagonal
        # approach here needs a shorter retreat before the arm can fold.
        # Only an upward load on the band can end the slow descent.
        for label in s.translate([_STILL, [0, 0, -0.014]], 90, "Seat"):
            hand, stand = self.headphone_forces()
            if hand < 0.1:
                raise RuntimeError("Headphones slipped before seating")
            yield label
            if stand > 0.8:
                break
        else:
            raise RuntimeError("No support under headband")

        supported_ticks = 0
        for label in s.move(s.target, 8, "Steady"):
            hand, stand = self.headphone_forces()
            supported_ticks += stand > 0.1
            yield label
        seat = self.items[5].get_transforms()[0].copy()
        if (
            supported_ticks < 5
            or stand <= 0.1
            or hand < 0.1
            or abs(seat[2] - pad[2]) > 0.005
            or np.linalg.norm(seat[:2] - pad[:2]) > 0.015
        ):
            raise RuntimeError("Headband not supported on saddle")

        # Unload the drives at the measured joint angles. Keep the wrist still
        # and the knuckles bent while the thumb backs out from under the band.
        relaxed = s.target.copy()
        relaxed[1, 7:] = s.hand.get_dof_positions()[0, s.ids][1, 7:]
        opened = relaxed.copy()
        opened[1, 7:] = [1.37, 0.14, 0.31, 0.50, 0.35] + [
            v for a in [0.04, 0, -0.03, -0.05] for v in [a, 0.86, 1.54, 0.92]
        ]
        # The middle fingertip is on the far side of the band.
        opened[1, 18] = 0.95
        clear = opened.copy()
        clear[1, 8] = -0.14
        # Fold the elbow back in front of the charger before returning
        # over the bin. A straight sweep home clips its near rim.
        above = clear.copy()
        above[1, :7] = [1.624, -1.613, -1.299, -2.210, 1.049, 0.902, 0.526]
        # Remember load transfer before the body sleeps and stops reporting impulses.
        support = None
        for label in chain(
            s.move(relaxed, 16, "Relax"),
            s.move(opened, 44, "Release"),
            s.move(clear, 28, "Rest"),
            s.translate([_STILL, [0.0, -0.049, 0.050]], 56, "Clear"),
            s.move(above, 78, "Clear"),
            s.move(s.home, 100, "Return"),
            s.move(s.home, 78, "Settle"),
        ):
            hand, stand = self.headphone_forces()
            pose = self.items[5].get_transforms()[0]
            if (
                np.linalg.norm(pose[:3] - seat[:3]) > 0.002
                or abs(pose[3:] @ seat[3:]) < np.cos(np.deg2rad(2))
            ):
                raise RuntimeError("Headphones moved during release")
            if label in ("Rest", "Clear", "Return", "Settle") and hand >= 0.03:
                raise RuntimeError("Hand caught the headband")
            if hand < 0.03 and stand > 0.1:
                support = pose[:3].copy()
            yield label
        hand, stand = self.headphone_forces()
        sleeping = not np.any(self.items[5].get_velocities()[0])
        supported = stand > 0.1 or (
            sleeping and support is not None and np.linalg.norm(self.pos(5) - support) < 0.003
        )
        x, y, z = self.pos(5) - pad
        upright = R.from_quat(self.items[5].get_transforms()[0, 3:]).as_matrix()[2, 2]
        if (
            hand >= 0.03
            or not supported
            or np.hypot(x, y) > 0.038
            or abs(z) > 0.028
            or upright < np.cos(np.deg2rad(20))
        ):
            raise RuntimeError("Headphones missed stand")

    def switch_off(self, sim):
        rest = self.key.get_transforms()[0, :3].copy()
        q = sim.home.copy()
        q[0] = INDEX_POSE[0]
        q = sim.shift(q, [rest + [0, 0, -0.006] - INDEX_PADS[0], [0, 0, 0]])
        hover = sim.shift(q, [[0, 0, 0.10], [0, 0, 0]])
        yield from sim.move(hover, 90, "Reach")
        for label in sim.move(q, 85, "Press"):
            force = np.linalg.norm(self.finger.get_contact_force_matrix(STEP))
            if rest[2] - self.key.get_transforms()[0, 2] > 0.004 and force > 0.5:
                self.off = True
            yield label
            if self.off:
                break
        yield from sim.move(hover, 55, "Release")
        yield from sim.move(sim.home, 90, "Return")
        if not self.off or abs(self.key.get_transforms()[0, 2] - rest[2]) > 0.001:
            raise RuntimeError("Press and release the lamp switch")
