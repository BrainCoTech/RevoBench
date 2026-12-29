"""Brace the camera throughout a two-step physical bayonet lens change."""

import numpy as np
from scipy.spatial.transform import Rotation as R

from .physics import BODY, STEP, show_pose

_STILL = [0, 0, 0]
_OPEN = [1.2, 0.05, 0.1, 0.1, 0.05] + [
    v for a in [0.07, 0, -0.042, -0.084] for v in [a, 0.18, 0.2, 0.12]
]
_CLOSED = [1.38, 0.59, 0.62, 0.55, 0.37] + [
    v for a in [0.05, 0, -0.03, -0.06] for v in [a, 0.9, 0.9, 0.54]
]
_WRAP = np.array(_OPEN) + 0.93 * (np.array(_CLOSED) - _OPEN)


class LensSwap:
    robot = "tabletop_revotron"
    actions = ("Remove 50mm", "Mount 85mm")
    targets = ("Camera + 50mm", "Camera + 85mm")

    def __init__(self, sim):
        # The stock palm and proximal shells allow 1.7 mm of overlap. Bring
        # them flush with the barrel without changing the fingertip pads.
        offsets = sim.hand.get_rest_offsets().copy()
        offsets[offsets < -0.001] = 0.0
        hand = np.array([0], np.int32)
        sim.hand.set_rest_offsets(offsets, hand)
        sim.hand.set_contact_offsets(np.full_like(offsets, 0.00025), hand)
        names = ["dslr_body", "lens_prime", "lens_tele"]
        self.objects = [sim.stage.GetPrimAtPath("/World/Objects/" + name) for name in names]
        self.items = [sim.view.create_rigid_body_view("/" + name) for name in names]
        tips = [
            [BODY + "/" + n for n in sim.meta.link_names if n.startswith(side + "_")]
            for side in ("left", "right")
        ]
        self.lens = sim.view.create_rigid_contact_view(
            ["/" + n for n in names], [tips[0] + tips[1]] * 3
        )
        self.mount = sim.view.create_rigid_contact_view(
            ["/lens_prime", "/lens_tele"], [["/dslr_body"]] * 2
        )

    def show(self):
        for o, item in zip(self.objects, self.items):
            show_pose(o, item.get_transforms()[0])

    def force(self):
        return (
            np.linalg.norm(self.lens.get_contact_force_matrix(STEP), axis=2)
            .reshape(3, 2, -1)
            .sum(axis=2)
        )

    def pos(self, i):
        return self.items[i].get_transforms()[0, :3].astype(float)

    def rot(self, i):
        return R.from_quat(self.items[i].get_transforms()[0, 3:])

    def run(self, s, index):
        if index:
            yield from self.install(s)
        else:
            yield from self.remove(s)

    def check_mount(self, i):
        # Measure the lens axis and bayonet angle relative to the moving camera.
        inverse = self.rot(0).inv()
        x, y, z = inverse.apply(self.pos(i) - self.pos(0))
        rotation = (inverse * self.rot(i)).as_matrix()
        tilt = 6 if i == 1 else 4.5
        if (
            np.hypot(x, y) > 0.0065
            or abs(z - 0.056) > 0.0055
            or rotation[2, 2] < np.cos(np.deg2rad(tilt))
        ):
            raise RuntimeError("Lens off axis")
        return np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))

    def check_brace(self, i):
        force = self.force()
        if (
            force[0, 0] < 1
            or force[i, 1] < 0.06
            or np.linalg.norm(self.pos(0)[:2] - [-0.065, 0.475]) > 0.01
        ):
            raise RuntimeError("Lost grip")

    def check_dock(self):
        x, y, z = self.pos(1)
        if (
            np.hypot(x - 0.09, y - 0.495) > 0.02
            or abs(z - 0.8285) > 0.008
            or self.rot(1).as_matrix()[2, 2] < np.cos(np.deg2rad(8))
            or self.force()[1, 1] > 0.03
        ):
            raise RuntimeError("50mm missed dock")

    def align(self, s, i, position, rotation, ticks, label):
        # Pivot the hand around the measured lens centre.
        pos = self.pos(i)
        radius = s.palms(s.target)[1, :3, 3] - pos
        turn = rotation * self.rot(i).inv()
        delta = position - pos + turn.apply(radius) - radius
        goal = s.shift(s.target, [_STILL, delta], [_STILL, turn.as_rotvec()])
        yield from s.move(goal, ticks, label)

    def twist(self, s, angle, label):
        # Rotate the wrist around the mount, preserving its offset from the lens axis.
        pivot = self.pos(0)
        rv = s.palms(s.target)[1, :3, 3] - pivot
        last = 0
        for u in np.arange(1, 261) / 260:
            k = u**3 * (10 + u * (6 * u - 15))
            da = (k - last) * np.deg2rad(angle)
            last = k
            turn = R.from_rotvec([0, 0, da])
            new = turn.apply(rv)
            goal = s.shift(s.target, [_STILL, new - rv], [_STILL, [0, 0, da]])
            rv = new
            yield s.step(goal, label)
        yield from s.move(s.target, 8, "Settle")

    def remove(self, s):
        s.set_hand_friction(0.95, 0.85)
        q = s.home.copy()
        # Approach the camera shoulder from the side. Keep the thumb clear
        # of the prism and the forearm above the table throughout both turns.
        q[0, :7] = [0.9214926, -0.8913592, -0.576459, -1.0652587, 1.1196061, -0.9057331, 0.6640598]
        q[1, :7] = [1.219623, -1.668148, -0.415219, -1.28027, 0.14344, 0.858369, 1.14733]
        q[0, 7:] = (
            [0.34, 0.04, 0.05, 0.05, 0.04]
            + [-0.02, 0.62, 0.98, 0.72]
            + [0, 0.62, 0.98, 0.72]
            + [0.02, 0.62, 0.92, 0.66]
            + [0.05, 0.64, 0.88, 0.6]
        )
        q[1, 7:] = _OPEN
        q = s.shift(q, [[-0.028, 0.004, -0.006], [0.001, 0.008, -0.001]])
        high = s.shift(q, [[-0.028, -0.025, 0.076], [0.025, -0.01, 0.038]])
        start = s.shift(q, [[0, 0, 0.042], _STILL])
        above = s.home.copy()
        above[1, :7] = [1.964507, -1.291237, -1.224647, -2.408899, 0.695727, 0.650733, -0.179881]
        # Clear the upright telephoto lens before crossing the bench.
        yield from s.move(above, 85, "Prepare")
        self.retract = high[0]
        yield from s.move(high, 115, "Reach")
        yield from s.move(start, 75, "Lower")
        close = start.copy()
        close[1, 7:] = _WRAP
        yield from s.move(close, 36, "Gripping")
        q[1] = close[1]
        yield from s.move(q, 45, "Seat")
        held = s.shift(q, [[0, 0, -0.009], _STILL])
        yield from s.move(held, 36, "Clamp")
        yield from s.move(held, 12, "Settle")
        self.check_brace(1)
        yield from self.twist(s, 85, "Unlock")
        if self.check_mount(1) < 40:
            raise RuntimeError("50mm still locked")
        yield from s.translate([_STILL, [0, 0, 0.072]], 55, "Lift")
        yield from s.move(s.target, 20, "Hold")
        if (
            self.pos(1)[2] - self.pos(0)[2] < 0.088
            or self.force()[1, 1] < 0.06
            or np.linalg.norm(self.mount.get_contact_force_matrix(STEP)[0, 0]) > 0.03
        ):
            raise RuntimeError("50mm not clear")
        goal = np.array([0.089, 0.490, 0.8285])
        for dz, ticks in ((0.085, 105), (0.022, 65)):
            orientation = R.from_euler("z", -165, degrees=True)
            yield from self.align(s, 1, goal + [0, 0, dz], orientation, ticks, "Dock")
        release = s.target.copy()
        release[1, 7:] = start[1, 7:]
        yield from s.move(release, 19, "Release")
        yield from s.translate([_STILL, [0, 0, 0.12]], 64, "Withdraw")
        self.check_dock()

    def install(self, s):
        q = s.target.copy()
        q[1, :7] = [1.258184, -1.418833, -1.236099, -1.097667, 0.603596, -0.093411, 0.308061]
        q[1, 7:] = _OPEN
        # Leave room for the taller lens hood inside the palm.
        q = s.shift(q, [_STILL, [0.002, 0, 0.005]])
        pre = R.from_matrix(s.palms(q)[1, :3, :3]).apply([-0.08, 0, -0.08])
        yield from s.move(s.shift(q, [_STILL, pre + [0, 0, 0.145]]), 85, "Reach 85mm")
        yield from s.move(s.shift(q, [_STILL, pre]), 65, "Lower")
        yield from s.move(q, 55, "Approach")
        grip = q.copy()
        grip[1, 7:] = _WRAP
        yield from s.move(grip, 48, "Grasp")
        yield from s.move(grip, 12, "Hold")
        yield from s.translate([_STILL, [0, 0, 0.105]], 80, "Lift 85mm")
        yield from s.move(s.target, 8, "Settle")
        if self.pos(2)[2] < 0.8635 or self.force()[2, 1] < 0.06:
            raise RuntimeError("85mm slipped")
        # Re-measure the grip at each waypoint. Enter with the lugs aligned to the slots.
        for dz, ticks in ((0.1, 125), (0.028, 60), (0.028, 26), (0.001, 50)):
            position = self.pos(0) + [0, 0, 0.056 + dz]
            orientation = self.rot(0) * R.from_euler("z", 55, degrees=True)
            yield from self.align(s, 2, position, orientation, ticks, "Align")
            yield from s.move(s.target, 8, "Check")
        yield from s.translate([[0, 0, -0.0005], _STILL], 24, "Brace")
        if self.check_mount(2) < 38:
            raise RuntimeError("85mm not seated")
        yield from self.twist(s, -48, "Lock")
        self.check_brace(2)
        if abs(self.check_mount(2)) > 18:
            raise RuntimeError("85mm not locked")
        release = s.target.copy()
        release[1, 7:] = _OPEN
        yield from s.move(release, 35, "Release")
        # Check the body is supporting the lens before the assembly falls asleep.
        if (
            self.force()[2, 1] > 0.03
            or np.linalg.norm(self.mount.get_contact_force_matrix(STEP)[1, 0]) < 0.05
        ):
            raise RuntimeError("85mm unsupported")
        yield from s.translate([_STILL, [0.045, -0.035, 0.10]], 65, "Withdraw")
        free = s.shift(s.target, [[0, 0, 0.022], _STILL])
        yield from s.move(free, 38, "Unclamp")
        free[0] = self.retract
        yield from s.move(free, 65, "Retract")
        yield from s.move(s.home, 100, "Return")
        self.check_dock()
        if abs(self.check_mount(2)) > 18 or self.force().max() > 0.03:
            raise RuntimeError("Check lens mount")
