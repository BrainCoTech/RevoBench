"""Grip the coffee handle and follow its passive hinge with the right hand."""

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP


class Coffee:
    actions = ("Turn Handle", "Return Handle")
    target = "handle"

    def __init__(self, sim):
        self.unit = sim.view.create_articulation_view("/root/mount")
        meta = self.unit.shared_metatype
        self.joint = meta.dof_names.index("RevoluteJoint_coffee_machine_6_middle")
        self.pivot = self.unit.get_link_transforms()[
            0, meta.link_names.index("E_portafilter_4"), :3
        ].copy()
        self.tips = sim.view.create_rigid_contact_view(
            [f"{BODY}/right_{digit}_DIP_Link" for digit in ("thumb", "index")],
            [["/root/E_portafilter_4"]] * 2,
        )
        handle = sim.stage.GetPrimAtPath("/World/Objects/coffee/Model/E_portafilter_4")
        with Usd.EditContext(sim.stage, sim.edits):
            self.rotation = UsdGeom.Xformable(handle).AddRotateZOp()
        self.open = sim.home.copy()
        # fmt: off
        self.open[1] = [
            0.058662, -1.040302, -0.217668, -1.736377, 0.251610, -0.397238, -0.605782,
            1.485349, 1.4127, 0.111167, 0.162833, 0.573494,
            -0.145062, 0.484701, 0.877318, 0.026223, *([0, 1.3, 1.3, 0.9] * 3),
        ]
        # fmt: on
        self.grip = self.open.copy()
        self.grip[1, 7:16] = (
            1.479562,
            1.4127,
            0.323293,
            0.226621,
            0.480729,
            -0.153292,
            0.740612,
            0.894038,
            -0.100083,
        )
        self.hover = sim.shift(self.open, [[0, 0, 0], [0, -0.144, 0.035]])
        # Keep the elbow and fingers clear of the steam wand.
        self.via = 0.55 * self.hover + 0.45 * sim.home
        self.via[1, [1, 3]] += [0.35, -0.36]
        self.via[1, 7:] = self.open[1, 7:]

    def angle(self):
        return float(np.degrees(self.unit.get_dof_positions()[0, self.joint]))

    def show(self):
        self.rotation.Set(self.angle())

    def force(self):
        return np.linalg.norm(self.tips.get_contact_force_matrix(STEP), axis=-1)

    def run(self, sim, index):
        if index == 0:
            yield from sim.move(self.via, 90, "Approaching")
            yield from sim.move(self.hover, 80, "Reaching")
            yield from sim.move(self.open, 82, "Aligning")
            yield from sim.move(self.grip, 65, "Grasping")
        # The pinch centre follows the hinge arc. A cylindrical grip allows
        # the wrist to turn just part of the way, leaving room at the joint limits.
        centre = np.array([-0.052, 0.416, 1.122])
        offset = sim.palms(self.grip)[1, :3, 3] - centre
        t = np.linspace(0, 1, 145)
        angles = 0.54 * t**3 * (10 - 15 * t + 6 * t**2)
        if index:
            angles = angles[::-1]
        path = Rotation.from_euler("z", angles).apply(centre - self.pivot)
        path += Rotation.from_euler("z", 0.4 * angles).apply(offset)
        contact = 0
        for delta, yaw in zip(np.diff(path, axis=0), np.diff(angles)):
            q = sim.shift(sim.target, [np.zeros(3), delta], [[0, 0, 0], [0, 0, 0.4 * yaw]])
            yield sim.step(q, "Returning handle" if index else "Turning handle")
            contact += int(self.force().min() > 0.1)
        if contact < 101 or abs(self.angle() - (0 if index else 30)) > 5:
            raise RuntimeError("Handle slipped")
        if index:
            yield from sim.move(self.open, 64, "Releasing")
            yield from sim.move(self.hover, 82, "Withdrawing")
            yield from sim.move(self.via, 80, "Clearing wand")
            yield from sim.move(sim.home, 95, "Returning home")
            for _ in range(60):
                yield sim.step(sim.home, "Checking release")
                if abs(self.angle()) > 5 or self.force().sum() > 0.2:
                    raise RuntimeError("Incomplete release")
