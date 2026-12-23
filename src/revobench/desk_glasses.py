"""Fold the hinged glasses, then carry the frame into its open case."""

import numpy as np
from scipy.spatial.transform import Rotation

from .glasses import Glasses
from .physics import STEP


class DeskGlasses(Glasses):
    actions = ("Fold Temples", "Store Glasses")

    def __init__(self, sim):
        super().__init__(sim)
        self.case = np.array(
            sim.stage.GetPrimAtPath("/World/Case").GetAttribute("xformOp:translate").Get()
        )
        self.support = sim.view.create_rigid_contact_view(
            ["/glasses/body_8", "/glasses/leg1_7", "/glasses/leg2_6"], [["/Case"]] * 3
        )

    def stored(self):
        pose = self.obj.get_root_transforms()[0]
        speed = self.obj.get_root_velocities()[0]
        return (
            np.all(abs(pose[:3] - self.case - [0, 0, 0.0202]) < [0.012, 0.014, 0.002])
            and Rotation.from_quat(pose[3:]).as_matrix()[2, 1] < -0.99
            and np.max(abs(self.obj.get_dof_positions()[0])) < 0.18
            and np.max(abs(self.obj.get_dof_velocities()[0])) < 0.15
            and np.linalg.norm(speed[:3]) < 0.01
            and np.linalg.norm(speed[3:]) < 0.1
            and self.forces.sum() < 0.05
        )

    def store(self, sim):
        inward = yield from self.grip(sim)
        yield from sim.translate([0, 0, 0.040], 75, "Lift")
        goal = self.case + [0, -0.014, 0.0595]
        delta = goal - self.obj.get_root_transforms()[0, :3]
        for label in sim.translate(delta, 145, "Carry"):
            if self.forces[0].min() < 0.1 or self.obj.get_root_transforms()[0, 2] < 0.86:
                raise RuntimeError("Frame slipped")
            yield label
        yield from sim.translate([0, 0, -0.032], 55, "Lower")
        # Slide forward on the lining so the free hinges fold back under the frame.
        yield from sim.translate([0, 0.014, -0.003], 75, "Tuck")
        yield from sim.translate(-inward * 0.48, 40, "Release")
        yield from sim.translate([0, 0, 0.043], 44, "Withdraw")
        yield from sim.move(sim.home, 120, "Return")

    def run(self, sim, index):
        if index == 0:
            yield from super().run(sim, index)
            return
        # Sleeping bodies stop emitting impulses. Keep the last supported pose after release.
        supported = None
        for label in self.store(sim):
            if (
                label in ("Release", "Withdraw", "Return")
                and self.forces.sum() < 0.05
                and self.support.get_contact_force_matrix(STEP)[:, 0, 2].sum() > 0.1
            ):
                supported = self.obj.get_root_transforms()[0, :3].copy()
            yield label
        for label in sim.move(sim.home, 30, "Check case"):
            if (
                supported is None
                or not self.stored()
                or np.linalg.norm(self.obj.get_root_transforms()[0, :3] - supported) > 0.003
            ):
                raise RuntimeError("Glasses must rest folded inside the case")
            yield label
