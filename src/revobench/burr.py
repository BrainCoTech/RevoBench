"""Brace a six-piece burr and park the key and locking post in their tray slots."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

# Palms on opposite ends of the two horizontal bars.
LEFT = [0.7991211, -0.7470598, -0.3697393, -1.7957085, -2.8536426, -0.3084076, 0.9766733]
RIGHT = [0.5444828, -1.1797497, -0.2518074, -1.1951339, -2.8360195, 0.3710168, 1.0925992]
# Keep the elbow out to leave vertical travel for extracting the post.
ABOVE_POST = [1.189849, -1.583723, -0.977635, -1.936332, 0.995774, 1.0422, -0.675563]
ZERO = [0, 0, 0]


# Finger rows run from thumb to little finger, in joint order.
# fmt: off
def pinch(side, t):
    k = -1 if side == 0 else 1
    return [
        0.92 - 0.08*t, 0.42 + 0.37*t, 0.28 + 0.56*t, 0.22 + 0.46*t, 0.15 + 0.28*t,
        -0.02*k, 0.22 + 0.60*t, 0.32 + 0.82*t, 0.18 + 0.36*t,
         0.02*k, 0.22 + 0.62*t, 0.32 + 0.84*t, 0.18 + 0.38*t,
        -0.02*k, 1.48, 1.50, 0.9,
        -0.04*k, 1.50, 1.50, 0.9,
    ]


def post_pinch(t):
    # Curl the middle finger clear of the adjacent post.
    return [
        0.72 - 0.06*t, 0.42 + 0.36*t, 0.28 + 0.56*t, 0.22 + 0.46*t, 0.15 + 0.26*t,
        -0.02, 0.22 + 0.60*t, 0.32 + 0.82*t, 0.18 + 0.36*t,
         0.00, 1.48, 1.50, 0.9,
        -0.02, 1.48, 1.50, 0.9,
        -0.04, 1.50, 1.50, 0.9,
    ]
# fmt: on


class Burr:
    robot = "tabletop_revotron"
    actions = ("Brace", "Pull Key", "Park Key", "Lift Post")
    targets = ("burr_x1", "Both bars", "Both bars", "Frame + post")

    def __init__(self, sim):
        sim.set_hand_friction(0.95, 0.85)
        # Keep the proximal shells flush with the mat while the key rolls
        # out of the pinch. Leave the compliant distal pads unchanged.
        offsets = sim.hand.get_rest_offsets().copy()
        offsets[offsets < -0.001] = 0.0
        sim.hand.set_rest_offsets(offsets, np.array([0], np.int32))
        self.blocks = sim.view.create_rigid_body_view("/burr_*")
        names = self.blocks.prim_paths
        self.post = names.index("/burr_z1")
        self.key = names.index("/burr_x0")
        self.brace = names.index("/burr_x1")
        self.initial = self.blocks.get_transforms()[:, :3].copy()
        self.objects = [sim.stage.GetPrimAtPath("/World/Objects" + name) for name in names]
        fingers = [
            f"{BODY}/{side}_{finger}_DIP_Link"
            for side in ("left", "right")
            for finger in ("thumb", "index", "middle")
        ]
        self.contact = sim.view.create_rigid_contact_view(fingers, [names] * len(fingers))

    def show(self):
        for obj, p in zip(self.objects, self.blocks.get_transforms()):
            show_pose(obj, p)

    def forces(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)

    def check_grip(self, *right):
        forces = self.forces()
        for i, bar in enumerate((self.brace, *right)):
            thumb, index, middle = forces[3 * i : 3 * i + 3, bar]
            if min(thumb, index + middle) < 1:
                raise RuntimeError("Lost grip on bar")

    def run(self, sim, index):
        if index == 0:
            seed = np.array([[*LEFT, *pinch(0, 0.52)], [*RIGHT, *pinch(1, 0.53)]])
            seed = sim.shift(seed, [[0, -0.001, 0], [0, -0.009, 0.004]])
            pre = sim.shift(seed, [[-0.058, 0, 0], [0.052, 0, 0]])
            high = sim.shift(pre, [[-0.02, -0.03, 0.095], [0.03, 0.02, 0.095]])
            yield from sim.move(high, 140, "Approach")
            yield from sim.move(pre, 90, "Lower")
            yield from sim.translate([[0.058, 0, 0], ZERO], 55, "Reach left")
            q = sim.target.copy()
            q[0, 7:] = pinch(0, 0.84)
            yield from sim.move(q, 38, "Clamp frame")
            self.check_grip()
        elif index == 1:
            yield from sim.translate([ZERO, [-0.052, 0, 0]], 55, "Reach right")
            q = sim.target.copy()
            q[1, 7:] = pinch(1, 0.85)
            yield from sim.move(q, 40, "Grip key")
            self.check_grip(self.key)
            yield from sim.translate([ZERO, [0.114, 0, 0]], 150, "Extract")
            yield from sim.move(sim.target, 24, "Hold clear")
            self.check_grip(self.key)
            if self.blocks.get_transforms()[self.key, 0] - self.initial[self.key, 0] < 0.101:
                raise RuntimeError("Key still in frame")
        elif index == 2:
            yield from self.park(sim)
            self.check_grip()
        else:
            yield from self.lift_post(sim)
        if index >= 2:
            self.check_key()
        drift = np.linalg.norm(self.blocks.get_transforms()[:, :3] - self.initial, axis=1)
        moving = [self.key, self.post] if index == 3 else [self.key]
        if np.delete(drift, moving).max() > 0.012:
            raise RuntimeError("Frame shifted")

    def park(self, sim):
        yield from sim.translate([ZERO, [0, 0, 0.09]], 85, "Lift")
        # The saddles sit 30 mm forward of the knuckles' extraction path.
        yield from sim.translate([ZERO, [0.077, -0.11, 0]], 125, "Carry")
        # Align the long axis with the two saddles, allowing the bar to roll in the pinch.
        for z, duration in [(0.969, 45), (0.908, 72), (0.887, 52)]:
            self.check_grip(self.key)
            p = self.blocks.get_transforms()[self.key].astype(float)
            c = sim.palms(sim.target)[1, :3, 3]
            r = Rotation.align_vectors([1, 0, 0], Rotation.from_quat(p[3:]).apply([1, 0, 0]))[0]
            goal = np.array([0.131, 0.408, z])
            q = sim.shift(sim.target, [ZERO, goal + r.apply(c - p[:3]) - c], [ZERO, r.as_rotvec()])
            yield from sim.move(q, duration, "Align")
            yield from sim.move(q, 8, "Steady")
        q = sim.target.copy()
        q[1, 7:] = pinch(1, 0.53)
        yield from sim.move(q, 70, "Release key")
        yield from sim.translate([ZERO, [0.064, 0, 0.016]], 85, "Withdraw right")
        yield from sim.move(sim.target, 40, "Settle")

    def lift_post(self, sim):
        yield from sim.translate([ZERO, [0, 0, 0.04]], 52, "Raise")
        post = sim.target.copy()
        post[1] = [*ABOVE_POST, *post_pinch(0.36)]
        post = sim.shift(post, [ZERO, [0.004, -0.001, -0.135]])
        high = sim.shift(post, [ZERO, [0, 0, 0.055]])
        relax = sim.target.copy()
        relax[1] = sim.home[1]
        yield from sim.move(relax, 125, "Clear frame")
        yield from sim.move(high, 155, "Approach post")
        yield from sim.move(post, 90, "Lower")
        close = post.copy()
        close[1, 7:] = post_pinch(0.89)
        yield from sim.move(close, 50, "Pinch")
        self.check_grip(self.post)
        yield from sim.translate([ZERO, [0, 0, 0.122]], 162, "Extract post")
        yield from sim.move(sim.target, 30, "Hold clear")
        if self.blocks.get_transforms()[self.post, 2] - self.initial[self.post, 2] < 0.108:
            raise RuntimeError("Post still in frame")
        yield from sim.translate([ZERO, [0.129, 0.026, -0.019]], 120, "Carry")
        # Align all three axes with the square socket before lowering the post.
        for z, ticks in [
            (1.0, 110),
            (0.963, 48),
            (0.93, 50),
            (0.920, 35),
            (0.908, 30),
            (0.897, 30),
        ]:
            self.check_grip(self.post)
            p = self.blocks.get_transforms()[self.post].astype(float)
            rot = Rotation.from_quat(p[3:]).inv()
            c = sim.palms(sim.target)[1, :3, 3]
            delta = np.array([0.145, 0.555, z]) + rot.apply(c - p[:3]) - c
            q = sim.shift(sim.target, [ZERO, delta], [ZERO, rot.as_rotvec()])
            yield from sim.move(q, ticks, "Seat post")
            yield from sim.move(sim.target, 10, "Steady")
        q = sim.target.copy()
        q[1, 7:] = post_pinch(0.36)
        yield from sim.move(q, 52, "Release post")
        yield from sim.translate([ZERO, [0, 0, 0.067]], 86, "Withdraw right")
        yield from sim.move(relax, 145, "Clear frame")
        # Unload the crossbar gradually so the remaining post stays seated.
        q = sim.shift(sim.target, [[0, -0.008, 0.001], ZERO])
        q[0, 7:] = pinch(0, 0.52)
        yield from sim.move(q, 45, "Release frame")
        yield from sim.translate([[-0.064, 0, 0], ZERO], 85, "Withdraw left")
        yield from sim.translate([[0, 0, 0.040], ZERO], 52, "Raise")
        yield from sim.move(sim.home, 173, "Home")
        p = self.blocks.get_transforms()[self.post]
        if (
            np.linalg.norm(p[:3] - [0.145, 0.555, 0.8915]) > 0.005
            or Rotation.from_quat(p[3:]).as_matrix()[2, 2] < 0.995
            or self.forces().max() > 0.1
        ):
            raise RuntimeError("Post not seated in socket")

    def check_key(self):
        p = self.blocks.get_transforms()[self.key]
        offset = np.abs(p[:3] - [0.123, 0.405, 0.865])
        if (
            np.any(offset > [0.012, 0.006, 0.003])
            or abs(Rotation.from_quat(p[3:]).as_matrix()[0, 0]) < 0.99
            or self.forces()[:, self.key].max() > 0.1
        ):
            raise RuntimeError("Key not seated in saddle")
