"""Cap a loose marker in both hands and put it away."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

# Wrist and two-finger pinch seed from Insert Pen, mirrored in joint space.
ARM = [1.94394, -1.49480, -1.44108, -2.10137, 1.60172, 0.17715, -0.66892]
OPEN = np.array(
    [1.47650, 1.42669, 0.25301, -0.01208, 0.92609, -0.14903, 1.50357, -0.08810, 0.04839]
)
PINCH = np.array(
    [1.47891, 1.42503, 0.30604, 0.01876, 0.96438, -0.17445, 1.55355, -0.08110, 0.15281]
)
WIDE = np.array(
    [1.47507, 1.42136, 0.20916, -0.04833, 0.78714, -0.16866, 1.47455, -0.11650, -0.17399]
)
ZERO = [0, 0, 0]
HOLD = [0.85, 0.77]
# Abduct the spare fingers before curling them so the index can straighten.
TUCK = [-0.24, 1.01, 1.37, 1.1, -0.15, 1.32, 1.37, 1.25, -0.07, 1.38, 1.37, 1.28]


def seated(points, axes):
    """Measure shoulder fit, insertion depth and whether the nib is inside the bore."""
    a, b = axes
    mouth = points[1] + 0.024 * b
    offset = mouth - (points[0] + 0.061 * a)
    tip = points[0] + 0.083 * a - mouth
    return (
        a @ b < -np.cos(np.deg2rad(7))
        and abs(offset @ a) < 0.0016
        and np.linalg.norm(np.cross(a, offset)) < 0.002
        and 0.020 < -tip @ b < 0.025
        and np.linalg.norm(np.cross(tip, b)) < 0.0035
    )


def in_cup(points, axes, up):
    """Check both the heel and where the shaft passes through the rim."""
    axis = axes[0]
    heel = points[0] - 0.079 * axis - points[2]
    cosine = up @ axis
    if not (up[2] > 0.995 and cosine > np.cos(np.deg2rad(30)) and 0.003 < heel @ up < 0.014):
        return False
    rim = heel + axis * ((0.092 - heel @ up) / cosine)
    return np.linalg.norm(np.cross(heel, up)) < 0.024 and np.linalg.norm(np.cross(rim, up)) < 0.025


class MarkerCapping:
    actions = ("Cap & Store",)
    target = "marker"

    def __init__(self, sim):
        sim.set_hand_friction(0.95, 0.85)
        paths = ["/marker", "/cap", "/cup"]
        self.items = [sim.view.create_rigid_body_view(p) for p in paths]
        self.parts = [sim.stage.GetPrimAtPath("/World/Objects" + p) for p in paths]
        self.tips = [
            f"{BODY}/{side}_{digit}_DIP_Link"
            for side in ("left", "right")
            for digit in ("thumb", "index")
        ]
        links = [
            f"{BODY}/{name}"
            for name in sim.meta.link_names
            if name.startswith(("left_", "right_", "Link"))
        ]
        # First four pads, then the three objects and the table, then the remaining links.
        filters = self.tips + paths + ["/Table"] + [name for name in links if name not in self.tips]
        self.contact = sim.view.create_rigid_contact_view(paths, [filters] * 3)
        self.initial, _ = self.poses()

    @staticmethod
    def hand_load(force):
        return force[:, :4].sum(axis=1) + force[:, 8:].sum(axis=1)

    def check_pinch(self, both):
        forces = self.forces()
        if not (forces[0, :2].min() > 0.1 and (not both or forces[1, 2:4].min() > 0.1)):
            raise RuntimeError("Lost fingertip contact")

    def check_cap(self):
        p, rot = self.poses()
        if not seated(p, rot[:2].apply([1, 0, 0])):
            raise RuntimeError("Cap failed to seat on the barrel")

    def show(self):
        for part, body in zip(self.parts, self.items):
            show_pose(part, body.get_transforms()[0])

    def forces(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)

    def poses(self):
        poses = np.stack([b.get_transforms()[0] for b in self.items]).astype(float)
        return poses[:, :3], Rotation.from_quat(poses[:, 3:])

    def pickup(self, sim):
        start, rot = self.poses()
        opened = sim.home.copy()
        opened[:, :7] = ARM
        opened[:, 7:16] = OPEN
        opened[:, 16:] = TUCK
        # Nominal pinch points in the open pose, in metres.
        ref = np.array([[-0.207, 0.36, 0.8318], [0.207, 0.36, 0.8318]])
        radius = sim.palms(opened)[:, :3, 3] - ref
        turn = rot[:2]
        # Pinch through the mass centres so neither part pendulums on the two pads.
        centers = np.array([body.get_coms()[0, :3] for body in self.items[:2]])
        delta = start[:2] - ref + turn.apply(radius + centers) - radius
        opened = sim.shift(opened, delta, turn.as_rotvec())
        high = sim.shift(opened, [[0, 0, 0.125]] * 2)
        closed = opened.copy()
        closed[:, 7:16] = OPEN + np.asarray(HOLD)[:, None] * (PINCH - OPEN)
        yield from sim.move(high, 100, "Reach")
        yield from sim.move(sim.shift(opened, [[0, 0, 0.0012]] * 2), 86, "Lower")
        yield from sim.move(closed, 50, "Pinch")
        yield from sim.move(closed, 16, "Secure")
        yield from sim.translate([[0, 0, 0.132], [0, 0, 0.17]], 88, "Lift")
        yield from sim.move(sim.target, 15, "Check")
        self.check_pinch(True)
        p, _ = self.poses()
        if not np.all(p[:2, 2] - self.initial[:2, 2] > 0.1):
            raise RuntimeError("Lift both parts clear of the table")

    def turn(self, sim):
        # Rotate each wrist around its own measured grasp, keeping the parts apart.
        p, rot = self.poses()
        radius = sim.palms(sim.target)[:, :3, 3] - p[:2]
        goal = np.array([[-0.041, 0.463, 0.990], [0.052, 0.472, 1.140]])
        final = Rotation.from_euler("ZY", [[-0.23, -np.pi / 2], [0.44, np.pi / 2]])
        full = (final * rot[:2].inv()).as_rotvec()
        last = 0
        for t in np.arange(1, 134) / 133:
            u = t**3 * (10 + t * (6 * t - 15))
            vector = full * (u - last)
            new = Rotation.from_rotvec(vector).apply(radius)
            d = (goal - p[:2]) * (u - last) + new - radius
            label = sim.step(sim.shift(sim.target, d, vector), "Turn")
            self.check_pinch(True)
            yield label
            radius, last = new, u
        yield from sim.move(sim.target, 16, "Steady")

    def align(self, sim, goals, ticks, label, lean=0.0):
        # Small tilt corrections about the held objects. The last approach leans toward the rim.
        p, rot = self.poses()
        palms = sim.palms(sim.target)[:, :3, 3]
        delta = np.zeros((2, 3))
        turn = np.zeros((2, 3))
        for i, goal in enumerate(goals):
            if goal is None:
                continue
            axis = rot[i].apply([1, 0, 0])
            turn[i] = np.cross(axis, [lean, 0, 1 - 2 * i])
            delta[i] = goal - palms[i] + Rotation.from_rotvec(turn[i]).apply(palms[i] - p[i])
        yield from sim.move(sim.shift(sim.target, delta, turn), ticks, label)
        yield from sim.move(sim.target, 12, label)

    def cap(self, sim):
        pen = np.array([0.008, 0.472, 0.986])
        # Heights are relative to the nib. The 22 mm nose enters the open end of the cap.
        for gap, ticks, label in [
            (0.042, 58, "Align"),
            (0.008, 40, "Aim"),
            (0.003, 25, "Guide"),
            (-0.010, 36, "Insert"),
            (-0.0219, 43, "Seat"),
        ]:
            for status in self.align(sim, [pen, pen + [0, 0, 0.107 + gap]], ticks, label):
                self.check_pinch(True)
                yield status
        self.check_cap()
        release = sim.target.copy()
        release[1, 7:16] = WIDE
        yield from sim.move(release, 48, "Open")
        yield from sim.translate([ZERO, [0.119, 0.04, 0.045]], 64, "Withdraw")
        free = sim.target.copy()
        free[1] = sim.home[1]
        yield from sim.move(free, 78, "Free right hand")
        self.check_cap()

    def carry(self, sim):
        p, _ = self.poses()
        top = p[2] + [0, 0, 0.200]
        yield from self.align(sim, [p[0] + [-0.012, 0.032, 0.032], None], 48, "Raise")
        yield from self.align(sim, [top, None], 88, "Carry")
        yield from self.align(sim, [top - [0, 0, 0.018], None], 32, "Center")
        yield from self.align(sim, [top + [0.007, 0, -0.083], None], 80, "Store", 0.085)

    def store(self, sim):
        for label in self.carry(sim):
            self.check_pinch(False)
            self.check_cap()
            forces = self.forces()
            if not (self.hand_load(forces)[1] < 0.01 and forces[1, 4] > 0.01):
                raise RuntimeError("The marker must carry the cap without the right hand")
            yield label
        p, rot = self.poses()
        heel = rot[2].inv().apply(p[0] - 0.079 * rot[0].apply([1, 0, 0]) - p[2])
        if not (0.005 < heel[2] < 0.065 and np.linalg.norm(heel[:2]) < 0.021):
            raise RuntimeError("Marker missed the opening")
        release = sim.target.copy()
        release[0, 7:16] = WIDE
        yield from sim.move(release, 43, "Release")
        yield from sim.translate([[-0.103, 0.02, 0.041], ZERO], 67, "Clear")
        yield from sim.move(sim.home, 113, "Home")

    def finish(self, sim):
        # Let the barrel settle against the rim, then require a full second of support.
        yield from sim.move(sim.home, 60, "Settle")
        initial, _ = self.poses()
        for label in sim.move(sim.home, 60, "Verify"):
            p, rot = self.poses()
            axes = rot[:2].apply([1, 0, 0])
            force = self.forces()
            if not (
                seated(p, axes)
                and in_cup(p, axes, rot[2].apply([0, 0, 1]))
                and force[1, 4] > 0.015
                and force[0, 6] > 0.13
                and force[:2, 7].max() < 0.01
                and self.hand_load(force).max() < 0.01
                and np.linalg.norm(p - initial, axis=1).max() < 0.002
            ):
                raise RuntimeError("The cup must support the capped marker after release")
            yield label

    def run(self, sim, index):
        for phase in (self.pickup, self.turn, self.cap, self.store, self.finish):
            for label in phase(sim):
                if np.linalg.norm(self.items[2].get_transforms()[0, :3] - self.initial[2]) > 0.005:
                    raise RuntimeError("Pen cup displaced")
                yield label
