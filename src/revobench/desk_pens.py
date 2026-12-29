"""Cap a marker, then sort three loose pens into their own coloured wells."""

import numpy as np
from scipy.spatial.transform import Rotation

from .desk_stationery import DeskContacts
from .marker_capping import ARM, OPEN, PINCH, TUCK, WIDE, ZERO, MarkerCapping
from .physics import BODY, STEP, show_pose


def pinch(sim, grip, turn, clearance, lift, *, clear_caddy):
    """Lift a horizontal pen or handle using the same thumb and index pad calibration."""
    q = sim.home.copy()
    q[1, :7] = ARM
    q[1, 7:16] = OPEN
    q[1, 16:] = TUCK
    ref = np.array([0.207, 0.36, 0.8318])
    radius = sim.palms(q)[1, :3, 3] - ref
    shift = grip - ref + turn.apply(radius) - radius
    opened = sim.shift(q, [ZERO, shift], [ZERO, turn.as_rotvec()])
    high = sim.shift(opened, [ZERO, [0, 0, clearance]])
    if clear_caddy:
        # For the rear pen, cross the caddy above the stored pens and descend
        # on the near side. The shortest joint path sweeps their exposed caps.
        via = sim.shift(high, [ZERO, [0, -0.085, 0.065]])
        yield from sim.move(via, 86, "Reach")
        yield from sim.move(high, 46, "Reach")
    else:
        yield from sim.move(high, 86, "Reach")
    yield from sim.move(sim.shift(opened, [ZERO, [0, 0, 0.0012]]), 70, "Lower")
    closed = opened.copy()
    closed[1, 7:16] = OPEN + 0.94 * (PINCH - OPEN)
    yield from sim.move(closed, 46, "Pinch")
    yield from sim.move(closed, 12, "Secure")
    yield from sim.translate([ZERO, [0, 0, lift]], 86, "Lift")
    q[1, 7:] = closed[1, 7:]
    return q, ref


def in_well(base, axis):
    """Pen heel and shaft at the lip, relative to the assigned well in the caddy."""
    if axis[2] < 0.94 or not 0.008 < base[2] < 0.015:
        return False
    rim = base + axis * ((0.104 - base[2]) / axis[2])
    return np.linalg.norm(base[:2]) < 0.018 and np.linalg.norm(rim[:2]) < 0.019


class DeskPens:
    robot = "tabletop_revotron"
    actions = ("Cap & Store", "Blue Pen", "Amber Pen", "Green Pen")
    targets = ("marker", "blue_pen", "amber_pen", "green_pen")
    target = targets[0]

    def __init__(self, sim):
        self.guard = DeskContacts(sim)
        self.before_step = self.guard.sample
        self.marker = MarkerCapping(sim)
        # The two hands hold different free bodies during the first skill.
        self.targets = (("marker", "cap"), *self.targets[1:])
        paths = ["/" + n for n in (*self.targets[1:], "caddy")]
        self.parts = [sim.stage.GetPrimAtPath("/World/Objects" + p) for p in paths]
        self.items = [sim.view.create_rigid_body_view(p) for p in paths]
        self.caddy = self.items[-1]
        self.initial = self.caddy.get_transforms()[0, :3].copy()
        fingers = [f"{BODY}/right_{d}_DIP_Link" for d in ("thumb", "index")]
        links = [
            f"{BODY}/{n}" for n in sim.meta.link_names if n.startswith(("left_", "right_", "Link"))
        ]
        filters = [
            "/caddy",
            "/Table",
            *fingers,
            *(p for p in links if p not in fingers),
        ]
        self.contact = sim.view.create_rigid_contact_view(paths[:3], [filters] * 3)

    def show(self):
        self.marker.show()
        for part, body in zip(self.parts, self.items):
            show_pose(part, body.get_transforms()[0])

    def forces(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)

    def well(self, i):
        pose = self.caddy.get_transforms()[0]
        return pose[:3] + Rotation.from_quat(pose[3:]).apply([(i - 1) * 0.081, 0, 0])

    def pen(self, i):
        pose = self.items[i].get_transforms()[0]
        axis = Rotation.from_quat(pose[3:]).apply([1, 0, 0])
        return pose[:3] - 0.0907 * axis, axis

    def run(self, sim, index):
        if index == 0:
            yield from self.marker.run(sim, 0)
            self.result = self.guard.verify()
            return
        i = index - 1
        seed, ref = yield from self.pickup(sim, i)
        for label in self.carry(sim, i, seed, ref):
            force = self.forces()[i]
            if force[2:4].min() < 0.1 or force[:2].sum() > 0.01:
                raise RuntimeError("Pen slipped or touched an obstacle")
            yield label
        heel = self.pen(i)[0] - self.well(i)
        if not (0.025 < heel[2] < 0.06 and np.linalg.norm(heel[:2]) < 0.015):
            raise RuntimeError("Missed the coloured well")
        # Keep both pads loaded until the heel is just above the 10 mm plinth.
        for label in sim.translate([ZERO, [0, 0, 0.012 - heel[2]]], 48, "Insert"):
            if self.forces()[i, 2:4].min() < 0.1:
                raise RuntimeError("Lost pen during final descent")
            yield label
        if i == 2:
            # The rear grip leaves the last pen nearly vertical on its bevel.
            # Put the heel down first, then tip it gently toward the outer lip.
            for label in sim.translate([ZERO, [0, 0, -0.005]], 54, "Insert"):
                force = self.forces()[i]
                if force[2:4].min() < 0.1:
                    raise RuntimeError("Lost pen before landing")
                yield label
                if force[0] > 0.13:
                    break
            else:
                raise RuntimeError("Pen heel must reach the organizer floor")
            yield from sim.translate([ZERO, [0.017, 0, -0.0006]], 75, "Insert")
        release = sim.target.copy()
        release[1, 7:16] = WIDE
        yield from sim.move(release, 42, "Release")
        yield from sim.translate([ZERO, [0, 0, 0.105]], 67, "Clear")
        yield from sim.move(sim.home, 90, "Home")
        # Validate the marker again too. All previously stored pens must stay put.
        start = [self.pen(j) for j in range(index)]
        for label in self.marker.finish(sim):
            self.check_stored(start)
            yield label
        self.result = self.guard.verify()

    def check_stored(self, start):
        cup = self.marker.items[2].get_transforms()[0, :3]
        if np.linalg.norm(cup - self.marker.initial[2]) > 0.005:
            raise RuntimeError("Pen cup displaced")
        tray = self.caddy.get_transforms()[0]
        rotation = Rotation.from_quat(tray[3:]).inv()
        if np.linalg.norm(tray[:3] - self.initial) > 0.005 or rotation.apply([0, 0, 1])[2] < 0.995:
            raise RuntimeError("Pen organizer displaced")
        forces = self.forces()
        for j, (initial, direction) in enumerate(start):
            base, axis = self.pen(j)
            if not (
                in_well(rotation.apply(base - self.well(j)), rotation.apply(axis))
                and forces[j, 0] > 0.13
                and forces[j, 1:].sum() < 0.01
                and np.linalg.norm(base - initial) < 0.002
                and np.linalg.norm(axis - direction) < 0.02
            ):
                raise RuntimeError("Each well must support its own pen")

    def pickup(self, sim, i):
        # Grasp 30 mm off-centre. Gravity pivots the long end down between the pads.
        pose = self.items[i].get_transforms()[0]
        yaw = Rotation.from_quat(pose[3:]).as_euler("xyz")[2]
        turn = Rotation.from_euler("z", yaw)
        grip = pose[:3] + turn.apply([0.03, 0, 0])
        return (yield from pinch(sim, grip, turn, 0.122, 0.123, clear_caddy=i == 2))

    def carry(self, sim, i, seed, ref):
        center = self.well(i)
        for offset, ticks in (([0, -0.087, 0.258], 110), ([0, 0, 0.275], 92)):
            ready = sim.shift(seed, [ZERO, center + offset - ref])
            yield from sim.move(ready, ticks, "Carry")
        yield from sim.move(sim.target, 30, "Steady")
        for ticks in (40, 28):
            shift = self.well(i) + [0, 0, 0.14] - self.pen(i)[0]
            yield from sim.translate([ZERO, shift], ticks, "Center")
        yield from sim.translate([ZERO, [0, 0, -0.096]], 78, "Insert")
