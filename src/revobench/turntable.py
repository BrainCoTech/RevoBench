"""Two index fingers scratch the vinyl and play the four spring-loaded pads."""

import numpy as np
from pxr import Gf, Usd, UsdGeom

from .physics import BODY, STEP, matrices


class Turntable:
    actions = ("DJ Set",)
    target = "vinyl"

    def __init__(self, sim):
        self.unit = sim.view.create_articulation_view("/DJConsole")
        parts = ["vinyl", "pad_0", "pad_1", "pad_2", "pad_3"]
        self.joints = [self.unit.shared_metatype.dof_names.index(p + "_joint") for p in parts]
        self.tips = sim.view.create_rigid_contact_view(
            [f"{BODY}/{side}_index_DIP_Link" for side in ("left", "right")],
            [[f"/DJConsole/{p}" for p in parts]] * 2,
        )
        for body in (sim.hand, self.unit):
            material = body.get_material_properties()
            material[..., :2] = (1.0, 0.9)
            body.set_material_properties(material, np.array([0], np.int32))
        model = sim.stage.GetPrimAtPath("/World/Objects/console/Model")
        with Usd.EditContext(sim.stage, sim.edits):
            self.links = [
                UsdGeom.Xformable(model.GetChild(name)).MakeMatrixXform()
                for name in self.unit.shared_metatype.link_names
            ]

    def show(self):
        poses = matrices(self.unit.get_link_transforms()[0])
        poses[:, :3, 3] -= poses[0, :3, 3].copy()
        for link, pose in zip(self.links, poses):
            link.Set(Gf.Matrix4d(pose.T.tolist()))

    def run(self, sim, index):
        def pose(angle, pad, left, right):
            record = [-0.215 + 0.07 * np.cos(angle), 0.44 + 0.07 * np.sin(angle), 0.884 + left]
            button = [0.148 + 0.058 * (pad % 2), 0.46 - 0.056 * (pad // 2), 0.8765 + right]
            return sim.point([record, button])

        ready = pose(0, 0, 0.085, 0.085)
        yield from sim.move(ready, 108, "Approaching")
        yield from sim.move(pose(-0.42, 0, -0.0055, 0.024), 60, "Cueing")
        for beat, pad in enumerate((0, 1, 2, 3, 2, 0, 3, 1)):
            pressed = False
            motion = set()
            for direction in (1, -1):
                goal = pose(0.42 * direction, pad, -0.0055, 0.023 if direction > 0 else -0.006)
                for q in sim.interpolate(goal, 24):
                    yield sim.step(q, f"Beat {beat + 1} / 8   ·   Pad {pad + 1}")
                    contact = np.linalg.norm(self.tips.get_contact_force_matrix(STEP), axis=-1)
                    if contact[0, 0] > 0.1:
                        speed = self.unit.get_dof_velocities()[0, self.joints[0]]
                        if abs(speed) > 0.5:
                            motion.add(np.sign(speed))
                    if contact[1, pad + 1] > 0.05:
                        pressed |= self.unit.get_dof_positions()[0, self.joints[pad + 1]] < -0.002
            if not pressed or len(motion) < 2:
                raise RuntimeError("Missed beat")
        yield from sim.move(ready, 64, "Releasing")
        yield from sim.move(sim.home, 108, "Returning home")
