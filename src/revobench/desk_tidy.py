"""Right-hand desk motions shared by the organization and drawer skills."""

from itertools import chain

import numpy as np
from scipy.spatial.transform import Rotation as R

from .physics import BODY, STEP, show_pose

_STILL = [0, 0, 0]
_RAISED = [1.964507, -1.291237, -1.224647, -2.408899, 0.695727, 0.650733, -0.179881]
_RELEASE = [1.10, 0.04, 0.05, 0.05, 0.04] + [0, 0.08, 0.08, 0.06] * 4


def discard_paper(s, paper, force, grasp_offset, *, near_charger=False):
    """Grasp a loose ball and carry it to the desk canister."""

    def pos():
        return paper.get_transforms()[0, :3].astype(float)

    q = s.home.copy()
    q[1, :7] = [1.743935, -1.074801, -0.941216, -2.003639, 1.143092, 0.529968, -0.359263]
    q[1, 7:] = [1.15, 0.1, 0.15, 0.15, 0.1] + [
        v for a in [0.04, 0, -0.03, -0.05] for v in [a, 0.25, 0.35, 0.25]
    ]
    if near_charger:
        # Curl the ring finger clear of the charging base before lowering.
        q[1, -7] = 0.50
    offset = pos() + grasp_offset - [0.125, 0.365, 0.8495]
    q = s.shift(q, [_STILL, offset])
    yield from s.move(s.shift(q, [_STILL, [0, 0, 0.075]]), 95, "Approach")
    yield from s.move(q, 45, "Lower")
    grip = q.copy()
    grip[1, 7:] = [1.4, 0.8, 0.8, 0.7, 0.55] + [
        v for a in [0.04, 0, -0.03, -0.05] for v in [a, 1.3, 1.3, 0.88]
    ]
    yield from s.move(grip, 34, "Grip")
    lift = grip.copy()
    lift[1, :7] = _RAISED
    lift = s.shift(lift, [_STILL, offset])
    yield from s.move(lift, 75, "Lift")
    yield from s.move(lift, 10, "Wait")
    if pos()[2] < 0.963 or force() < 0.03:
        raise RuntimeError("Paper slipped")
    yield from s.translate([_STILL, [0.435, 0.455, 1.0975] - pos()], 117, "Carry")
    yield from s.move(s.target, 14, "Steady")
    if pos()[2] < 0.963 or force() < 0.03:
        raise RuntimeError("Paper slipped")
    release = s.target.copy()
    release[1, 7:] = _RELEASE
    yield from s.move(release, 30, "Release")
    yield from s.move(release, 20, "Settle")
    yield from s.move(s.shift(release, [_STILL, [-0.04, 0.05, 0.04]]), 45, "Clear")
    yield from s.move(s.home, 80, "Return")


class DeskTidy:
    """Physical objects and support checks for Desk Organization."""

    def __init__(self, sim):
        self.names = [
            "paper_ball_2",
            "paper_ball_1",
            "smartphone",
            "wood_lamp_base",
            "led_light_bulb",
            "over_ear_headphones",
        ]
        self.objects = [sim.stage.GetPrimAtPath("/World/Objects/" + name) for name in self.names]
        self.items = [sim.view.create_rigid_body_view("/" + name) for name in self.names]
        tips = [BODY + "/" + n for n in sim.meta.link_names if n.startswith("right_")]
        pads = [path for path in tips if path.endswith("_DIP_Link")]
        stands = ["/metal_phone_stand", "/wireless_charger_stand", "/headphone_stand"]
        self.stands = sim.view.create_rigid_contact_view(pads, [stands] * len(pads))
        self.approaching_phone = False
        self.hp = sim.view.create_rigid_contact_view(
            ["/over_ear_headphones"], [tips + ["/headphone_stand"]]
        )
        self.pad = sim.view.create_rigid_contact_view(
            ["/smartphone"], [["/wireless_charger_stand"]]
        )
        self.contact = sim.view.create_rigid_contact_view(
            ["/" + n for n in self.names[:3]], [tips] * 3
        )

    def show(self):
        for o, item in zip(self.objects, self.items):
            show_pose(o, item.get_transforms()[0])

    def force(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=2).sum(axis=1)

    def pos(self, i):
        return self.items[i].get_transforms()[0, :3].astype(float)

    def in_bin(self, i):
        x, y, z = self.pos(i)
        return (
            np.hypot(x - 0.435, y - 0.455) < 0.06 and 0.8325 < z < 0.9895 and self.force()[i] < 0.03
        )

    def before_step(self):
        # Inspect each 480 Hz impulse. A glancing contact can disappear between UI ticks.
        if np.any(self.stands.get_contact_force_matrix(STEP)):
            raise RuntimeError("Fingertip touched a stand")
        if self.approaching_phone and self.force()[2] > 0:
            raise RuntimeError("Hand touched phone before grip")

    def phone(self, s):
        p = self.pos(2)
        rot = R.from_quat(self.items[2].get_transforms()[0, 3:])
        # Grasp across the top of the tilted phone in its measured frame.
        b = np.deg2rad(115)
        z = rot.apply([np.cos(b), np.sin(b), 0])
        x = rot.apply([-np.sin(b), np.cos(b), 0])
        g = R.from_matrix(np.column_stack([x, np.cross(z, x), z]))
        goal = p + rot.apply([0.022, 0.010, 0.134]) - g.apply([0.042, 0.004, 0.106])
        q = s.home.copy()
        q[1, :7] = [1.045756, -1.546514, -1.461299, -1.131443, -0.152938, 0.453857, -0.224811]
        q[1, 7:] = [1.12, 0.02, 0.06, 0.06, 0.04] + [
            v for a in [0.07, 0, -0.05, -0.08] for v in [a, 0.06, 0.08, 0.04]
        ]
        palm = s.palms(q)[1]
        q = s.shift(
            q,
            [_STILL, goal - palm[:3, 3]],
            [_STILL, (g * R.from_matrix(palm[:3, :3]).inv()).as_rotvec()],
        )
        above = s.home.copy()
        above[1, :7] = _RAISED
        yield from s.move(above, 85, "Prepare")
        # Complete the wrist turn in front of the phone, then cross above its top edge.
        high = s.shift(q, [_STILL, rot.apply([0, 0, 0.139])])
        pre = s.shift(high, [_STILL, [0.012, -0.143, 0.021]])
        self.approaching_phone = True
        try:
            yield from s.move(pre, 85, "Approach")
            yield from s.move(high, 70, "Approach")
            yield from s.move(q, 90, "Descend")
            self.before_step()  # Include the last substep before closing.
        finally:
            self.approaching_phone = False
        grip = q.copy()
        grip[1, 7:] = [1.42, 0.9, 0.8752, 0.784, 0.5844] + [
            v for a in [0.04, 0, -0.03, -0.05] for v in [a, 1.42, 1.44, 0.96]
        ]
        grip[1, 7:] = q[1, 7:] + 0.76 * (grip[1, 7:] - q[1, 7:])
        # Keep the little finger outside the backplate on both stands.
        grip[1, -4:] = [-0.05, 0.63, 0.58, 0.40]
        yield from s.move(grip, 70, "Grip")
        yield from s.translate([_STILL, rot.apply([0, 0, 0.108])], 75, "Lift")
        if self.pos(2)[2] < 0.9075 or self.force()[2] < 0.1:
            raise RuntimeError("Phone slipped")
        pad = np.array([-0.033, 0.5444, 0.8409])
        rr = R.from_euler("x", -22, degrees=True)
        # Correct in-hand slip just before seating the phone behind the retaining lip.
        for y, z, ticks in ((-0.015, 0.115, 120), (0.001, 0.058, 65), (0.001, 0.0015, 66)):
            pos = self.pos(2)
            turn = rr * R.from_quat(self.items[2].get_transforms()[0, 3:]).inv()
            off = s.palms(s.target)[1, :3, 3] - pos
            delta = pad + rr.apply([0, y, z]) - pos + turn.apply(off) - off
            yield from s.move(
                s.shift(s.target, [_STILL, delta], [_STILL, turn.as_rotvec()]), ticks, "Place"
            )
        release = s.target.copy()
        release[1, 7:] = np.minimum(release[1, 7:], s.hand.get_dof_positions()[0, s.ids][1, 7:])
        yield from s.move(release, 22, "Relax")
        release = s.target.copy()
        release[1, 7:] = _RELEASE
        # A firmly seated phone may sleep before the fingers finish opening.
        supported = None
        for ticks, phase in ((26, "Release"), (16, "Rest")):
            for label in s.move(release, ticks, phase):
                if (
                    self.force()[2] < 0.03
                    and np.linalg.norm(self.pad.get_contact_force_matrix(STEP)) > 0.1
                ):
                    supported = self.pos(2)
                yield label
        yield from s.translate([_STILL, rr.apply([0.045, -0.035, 0.075])], 55, "Clear")
        yield from s.move(pre, 85, "Return")
        yield from s.move(above, 85, "Return")
        yield from s.move(s.home, 80, "Return")
        p = self.pos(2)
        tilt = R.from_quat(self.items[2].get_transforms()[0, 3:]).as_matrix()[2, 2]
        if not (
            np.linalg.norm((p - pad)[:2]) < 0.03
            and abs(p[2] - pad[2]) < 0.024
            and np.cos(np.deg2rad(36)) < tilt < np.cos(np.deg2rad(10))
            and self.force()[2] < 0.03
            and supported is not None
            and np.linalg.norm(p - supported) < 0.003
        ):
            raise RuntimeError("Phone not seated")

    def hang(self, s):
        pad = np.array([0.295, 0.635, 1.0617])
        q = s.home.copy()
        q[1, :7] = [1.728999, -0.819072, -1.080947, -2.025303, 0.950315, 0.609878, -0.552504]
        q[1, 7:] = [1.15, 0.1, 0.15, 0.15, 0.1] + [
            v for a in [0.04, 0, -0.03, -0.05] for v in [a, 0.25, 0.35, 0.25]
        ]
        q = s.shift(q, [_STILL, [0, 0, 0.003]])
        yield from s.move(s.shift(q, [_STILL, [0, 0, 0.099]]), 110, "Approach")
        yield from s.move(s.shift(q, [_STILL, [0, 0, 0.026]]), 55, "Lower")
        q[1, 7:] = [1.42, 0.90, 0.92, 0.82, 0.60] + [
            v for a in [0.04, 0, -0.03, -0.05] for v in [a, 1.42, 1.44, 0.96]
        ]
        q[1, 7:] = s.target[1, 7:] + 0.8 * (q[1, 7:] - s.target[1, 7:])
        yield from s.move(q, 65, "Grip")
        yield from s.move(q, 15, "Hold")
        yield from s.translate([_STILL, [0, 0, 0.095]], 65, "Lift")
        yield from s.translate([_STILL, [0.045, 0.055, 0.09]], 75, "Lift")
        yield from s.move(s.target, 8, "Hold")
        if self.pos(5)[2] < 0.9825 or self.headphone_forces()[0] < 0.1:
            raise RuntimeError("Headphones slipped")
        # Turn upright in front of the post. Angle the band across the saddle so
        # the thumb has room to uncurl and the wrist passes beside the bin.
        across = R.from_euler("xyz", [3, 2, -47], degrees=True)
        for shift, frac, orientation, ticks in (
            ([-0.04, -0.205, 0.14], 0.54, None, 90),
            ([-0.045, -0.165, 0.13], 1, None, 92),
            ([-0.005, -0.09, 0.105], 1, None, 70),
            ([-0.008, -0.035, 0.078], 1, R.from_euler("z", -25, degrees=True), 60),
            ([-0.006, -0.008, 0.042], 1, across, 60),
            ([-0.007, -0.008, 0.012], 1, across, 52),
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
            yield from s.move(
                s.shift(s.target, [_STILL, delta], [_STILL, turn.as_rotvec()]), ticks, "Hang"
            )
            yield from s.move(s.target, 8, "Check")
        yield from self.seat_headphones(s, pad)

    def seat_headphones(self, s, pad):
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
        # Remember load transfer before the body sleeps and stops reporting impulses.
        support = None
        for label in chain(
            s.move(relaxed, 16, "Relax"),
            s.move(opened, 44, "Release"),
            s.move(clear, 28, "Rest"),
            s.translate([_STILL, [-0.048, -0.067, 0.129]], 88, "Clear"),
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

    def headphone_forces(self):
        forces = self.hp.get_contact_force_matrix(STEP)[0]
        return np.linalg.norm(forces[:-1], axis=-1).sum(), forces[-1, 2]
