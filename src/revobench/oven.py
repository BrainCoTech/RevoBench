"""Carry the Dutch oven by its two side handles."""

import numpy as np

from .physics import BODY, STEP, show_pose

# Each wrist approaches from the outside. The thumb closes over the handle
# while the index and middle fingertips support it from below.
# fmt: off
OPEN = np.array([
    [
        0.8663, -0.5635, -0.5626, -1.5427, -2.2139, 0.8116, 0.552,
        1.0248, -0.2303, 0.4006, -0.178, 0.9532,
        -0.045, 0.7833, 0.7914, 0.2985,
        -0.048, 0.7731, 1.0043, 0.2138,
        -0.055, 1.3, 1.3, 0.8,
        -0.06, 1.3, 1.3, 0.8,
    ],
    [
        0.6532415, -0.2589656, -0.2109746, -1.999874, -2.3529236, 0.229818, 0.5049999,
        0.0437, 0.5976, 1.1828, 0.3066, 0.5528,
        -0.02, -0.0368, 0.5114, 0.8081,
        -0.02, -0.0245, 0.6868, 0.4201,
        0.034, 1.5829, 1.3, 0.8,
        0, 1.3, 1.3, 0.8,
    ],
])
# fmt: on
# fmt: off
GRIP = [
    [
        0.9632, 0.2878, 0.4599, -0.0106, 1.327,
        -0.045, 1.5469, 0.2001, -0.2552,
        -0.048, 1.5829, 0.3863, -0.3219,
    ],
    [
        0.52, 0.992, 1.3187, 0.07, 0.1562,
        -0.02, -0.0876, 1.5, -0.173,
        -0.02, 0.0397, 1.48, 0.1465,
    ],
]
# fmt: on


class Oven:
    actions = ("Carry Pot",)
    target = "object_0_dutch_oven"

    def __init__(self, sim):
        self.obj = sim.stage.GetPrimAtPath("/World/Objects/" + self.target)
        self.body = sim.view.create_rigid_body_view("/Pot")
        tips = [
            f"{BODY}/{side}_{finger}_DIP_Link"
            for side in ("left", "right")
            for finger in ("thumb", "index", "middle")
        ]
        self.contact = sim.view.create_rigid_contact_view("/Pot", tips)

    def show(self):
        show_pose(self.obj, self.body.get_transforms()[0])

    def forces(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=2).reshape(2, 3)

    def run(self, sim, index):
        outside = sim.shift(OPEN, [[-0.06, 0, 0], [0.06, 0, 0]])
        above = sim.shift(OPEN, [[-0.07, -0.035, 0.13], [0.075, 0.018, 0.14]])
        yield from sim.move(sim.shift(sim.home, [0, 0, 0.15]), 58, "Raising hands")
        yield from sim.move(above, 150, "Reaching")
        yield from sim.move(outside, 72, "Lowering hands")
        yield from sim.move(OPEN, 72, "Aligning")
        start = float(self.body.get_transforms()[0, 2])
        closed = OPEN.copy()
        closed[:, 7:20] = GRIP
        yield from sim.move(closed, 100, "Grasping")
        yield from sim.move(closed, 42, "Holding")
        if self.forces().sum(axis=1).min() < 0.2:
            raise RuntimeError("Handle missed")
        yield from sim.translate([0, 0, 0.084], 132, "Lifting")
        if self.body.get_transforms()[0, 2] - start < 0.06:
            raise RuntimeError("Lift failed")
        yield from sim.translate([0.237, 0.112, -0.04], 184, "Carrying")
        yield from sim.translate([0, 0, -0.035], 80, "Setting down")
        released = sim.target.copy()
        released[:, 7:] = OPEN[:, 7:]
        yield from sim.move(released, 80, "Releasing")
        stable = 0
        for label in sim.translate([[-0.06, -0.07, 0], [0.04, -0.07, 0]], 90, "Withdrawing"):
            speed = np.linalg.norm(self.body.get_velocities()[0, :3])
            stable = stable + 1 if speed < 0.025 and self.forces().sum() < 0.2 else 0
            yield label
        pose = self.body.get_transforms()[0]
        if (
            stable < 60
            or np.linalg.norm(pose[:2] - [0.25, 0.6]) > 0.035
            or abs(pose[2] - start) > 0.012
            or pose[3] ** 2 + pose[4] ** 2 > 0.03
        ):
            raise RuntimeError("Pot not settled")
