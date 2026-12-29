"""Clear the tea scoop and the cup's removable lid before hanging the cup."""

import numpy as np
from scipy.spatial.transform import Rotation

from .cup import Cup, pose
from .marker_capping import ARM, OPEN, PINCH, ZERO
from .physics import BODY, STEP, show_pose

# Offsets of the handle pinch and the released centre in the divided tray.
GRIPS = ((-0.0115, 0, 0.002), (0, 0, 0.027))
SEATS = ((0, 0.058, 0.0176), (0, -0.034, 0.0123))
REFERENCE = np.array([0.207, 0.36, 0.8318])


def pinch(sim, grip, turn, clearance, lift):
    """Oppose the two pads while keeping the other fingers clear of the index."""
    seed = sim.home.copy()
    seed[1, :7] = ARM
    seed[1, 7:16] = OPEN
    seed[1, 16:] = [-0.25, 0.82, 1.37, 1.1] * 3
    arm = sim.palms(seed)[1, :3, 3] - REFERENCE
    shift = grip - REFERENCE + turn.apply(arm) - arm
    opened = sim.shift(seed, [ZERO, shift], [ZERO, turn.as_rotvec()])
    high = sim.shift(opened, [ZERO, [0, 0, clearance]])
    yield from sim.move(high, 72, "Reach")
    yield from sim.move(opened, 58, "Lower")
    closed = opened.copy()
    closed[1, 7:16] = PINCH
    yield from sim.move(closed, 46, "Pinch")
    yield from sim.move(closed, 8, "Secure")
    yield from sim.translate([ZERO, [0, 0, lift]], 72, "Lift")
    seed[1, 7:16] = PINCH
    return seed


class DeskCup:
    actions = ("Store Scoop", "Remove Lid", "Hang Cup")
    targets = ("scoop", "lid", Cup.target)
    target = targets[0]

    def __init__(self, sim):
        self.hang = Cup(sim)
        names = ("scoop", "lid", "tea_tray")
        self.parts = [sim.stage.GetPrimAtPath("/World/Objects/" + n) for n in names]
        self.items = [sim.view.create_rigid_body_view("/" + n) for n in names]
        fingers = [f"{BODY}/right_{d}_DIP_Link" for d in ("thumb", "index")]
        links = [
            f"{BODY}/{n}"
            for n in sim.meta.link_names
            if n.startswith(("left_", "right_", "Link"))
        ]
        filters = [
            "/tea_tray",
            "/cup",
            "/Table",
            *fingers,
            *(p for p in links if p not in fingers),
        ]
        self.contact = sim.view.create_rigid_contact_view(["/scoop", "/lid"], [filters] * 2)
        self.initial = self.position(2)[0]

    def show(self):
        self.hang.show()
        for part, body in zip(self.parts, self.items):
            show_pose(part, body.get_transforms()[0])

    def forces(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)

    def position(self, i):
        return pose(self.items[i].get_transforms()[0])

    def check_tray(self, count):
        p, rot = self.position(2)
        if np.linalg.norm(p - self.initial) > 0.005 or rot.magnitude() > 0.04:
            raise RuntimeError("Tea tray moved")
        forces = self.forces()
        for i in range(count):
            obj, turn = self.position(i)
            delta = rot.inv().apply(obj - p) - SEATS[i]
            if not (
                np.linalg.norm(delta) < 0.008
                and abs(delta[2]) < 0.002
                and (rot.inv() * turn).magnitude() < 0.12
                and forces[i, 0] > 0.1
                and forces[i, 1:].sum() < 0.01
            ):
                raise RuntimeError("The tray must support the released " + self.targets[i])

    def run(self, sim, index):
        if index == 2:
            self.check_tray(2)
            for label in self.hang.run(sim, 0):
                self.check_tray(2)
                yield label
            return

        if index == 0:
            yield from sim.move(sim.home, 18, "Settle")
        if self.forces()[1, 1] < 0.15:
            raise RuntimeError("Lid must start on the cup")
        obj, rot = self.position(index)
        turn = Rotation.from_euler("z", rot.as_euler("xyz")[2])
        grip = obj + rot.apply(GRIPS[index])
        seed = yield from pinch(sim, grip, turn, (0.11, 0.077)[index], (0.16, 0.071)[index])
        if self.position(index)[0][2] - obj[2] < 0.06:
            raise RuntimeError("Missed the handle")
        for label in self.carry(sim, index, seed):
            f = self.forces()[index]
            if f[3:5].min() < 0.1 or f[:3].sum() > 0.01:
                raise RuntimeError("Handle slipped or touched an obstacle")
            yield label
        if index == 1:
            # Ease the low edge onto the floor as the compliant pads unload.
            tray, rot = self.position(2)
            dz = (tray + rot.apply(SEATS[index]) - self.position(index)[0])[2]
            yield from sim.translate([ZERO, [0, 0, dz]], 20, "Seat lid")
        release = sim.target.copy()
        release[1, 7:16] = OPEN
        yield from sim.move(release, 45, "Release")
        yield from sim.translate([ZERO, [0, 0, 0.09]], 54, "Clear")
        yield from sim.move(sim.home, 76, "Home")
        for label in sim.move(sim.home, 26, "Check"):
            self.check_tray(index + 1)
            yield label

    def carry(self, sim, index, seed):
        p, rot = self.position(2)
        goal = p + rot.apply(SEATS[index])
        ready = sim.shift(seed, [ZERO, goal + GRIPS[index] - REFERENCE + [0, 0, 0.156]])
        yield from sim.move(ready, (112, 90)[index], "Carry")
        yield from sim.move(ready, 8, "Steady")
        # Keep the broad lid close to the tray so its edge cannot fall hard
        # onto the floor as the pads ease off the handle.
        clearance = 0.003 if index == 0 else 0.001
        for height, ticks in ((0.06, 55), (clearance, 53)):
            delta = goal + [0, 0, height] - self.position(index)[0]
            yield from sim.translate([ZERO, delta], ticks, "Place")
