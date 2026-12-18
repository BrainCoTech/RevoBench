"""Bilateral pinch and measured insertion of the free DIMM, followed by a switch press."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose
from .power import Power

SLOT = np.array([0.0, 0.535, 0.8635])


class Desktop:
    actions = ("Install DIMM", "Power On")
    targets = ("dimm", "power_cap")

    def __init__(self, sim):
        self.obj = sim.stage.GetPrimAtPath("/World/Objects/dimm")
        self.body = sim.view.create_rigid_body_view("/keyed_dimm")
        self.power = Power(sim)
        tips = [f"{BODY}/{s}_{f}_DIP_Link" for s in ("left", "right") for f in ("thumb", "index")]
        self.contact = sim.view.create_rigid_contact_view("/keyed_dimm", [*tips, "/service_desktop"])

    def show(self):
        show_pose(self.obj, self.body.get_transforms()[0])
        self.power.show()

    def pose(self):
        pose = self.body.get_transforms()[0]
        return pose[:3].copy(), Rotation.from_quat(pose[3:])

    def forces(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP)[0], axis=1)

    def seated(self):
        pos, turn = self.pose()
        ends = pos - SLOT + turn.apply([[-0.0665, 0, 0], [0.0665, 0, 0]])
        return (
            abs(pos[0]) < 0.0016
            and abs(ends[:, 1]).max() < 0.0019
            and abs(ends[:, 2]).max() < 0.0012
            and turn.magnitude() < np.deg2rad(3.5)
        )

    def align(self, sim, dz, ticks, label):
        pos, turn = self.pose()
        palms = sim.palms(sim.target)[:, :3, 3]
        delta = SLOT + [0, 0, dz] + turn.inv().apply(palms - pos) - palms
        goal = sim.shift(sim.target, delta, turn.inv().as_rotvec())
        yield from sim.move(goal, ticks, label)

    def run(self, sim, index):
        if index:
            if not self.seated():
                raise RuntimeError("DIMM out of socket")
            yield from self.power.run(sim)
            if not self.seated():
                raise RuntimeError("DIMM moved")
            return

        # Opposed optical pads at both ends of the heat spreader. Only thumb and
        # index angles change when opening the pinch.
        # fmt: off
        grip = np.array([
            [
                1.481353, -1.293019, -1.160588, -1.902702, 0.957596, 0.287851, -0.651689,
                1.346694, 1.3448, 0.703709, -0.068721, 0.285762,
                -0.174499, 1.417061, 0.074261, 0.10997,
                -0.15, 1.3, 1.21, 1.14,
                0.084959, 1.484433, 1.18034, 1.12219,
                0.174499, 1.582999, 1.505698, 1.12,
            ],
            [
                1.48155, -1.293588, -1.163072, -1.902164, 0.958308, 0.278497, -0.65581,
                1.346496, 1.344115, 0.705438, -0.068314, 0.282546,
                -0.174499, 1.415015, 0.076056, 0.108756,
                -0.15, 1.3, 1.21, 1.14,
                0.028267, 1.537722, 1.08827, 1.08919,
                0.174499, 1.582999, 1.46269, 1.12,
            ],
        ])
        # fmt: on
        spread = grip.copy()
        # fmt: off
        spread[:, 7:16] = [
            [
                1.325571, 1.316769, 0.535214, 0.051218, -0.088702,
                -0.174499, 1.002215, 0.518012, 0.26704,
            ],
            [
                1.325179, 1.316825, 0.538274, 0.046252, -0.083506,
                -0.174499, 1.018008, 0.477345, 0.285415,
            ],
        ]
        # fmt: on
        yield from sim.move(sim.shift(spread, [0, 0, 0.095]), 130, "Approaching")
        yield from sim.move(spread, 72, "Lowering")
        yield from sim.move(grip, 60, "Gripping")
        yield from sim.move(grip, 20, "Gripping")
        if self.forces()[:4].min() < 0.04:
            raise RuntimeError("Grip missed")
        yield from sim.move(sim.shift(grip, [0, 0, 0.044]), 60, "Lifting")
        if self.pose()[0][2] < 0.9085:
            raise RuntimeError("DIMM slipped")
        yield from self.align(sim, 0.064, 84, "Carrying")
        yield from self.align(sim, 0.015, 60, "Aligning")
        for _ in range(6):
            yield from self.align(sim, 0.011, 36, "Aligning")
            yield from sim.move(sim.target, 16, "Aligning")
            pos, turn = self.pose()
            if abs((pos - SLOT)[:2]).max() < 0.00045 and turn.magnitude() < np.deg2rad(1.2):
                break
        else:
            raise RuntimeError("Missed socket")
        yield from self.align(sim, -0.0007, 50, "Seating")
        yield from self.align(sim, -0.0005, 26, "Seating")
        if not self.seated() or self.forces()[-1] < 0.35:
            raise RuntimeError("DIMM not seated")
        release = sim.target.copy()
        release[:, 7:] = spread[:, 7:]
        yield from sim.move(release, 42, "Releasing")
        yield from sim.move(sim.shift(release, [0, -0.008, 0.095]), 72, "Withdrawing")
        yield from sim.move(sim.home, 130, "Returning home")
        for _ in range(30):
            yield sim.step(sim.home, "Checking socket")
            if not self.seated() or self.forces()[:4].max() >= 0.04:
                raise RuntimeError("DIMM shifted")
