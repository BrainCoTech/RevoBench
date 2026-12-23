"""Both index pads fold the free glasses about their passive hinges."""

import numpy as np
from pxr import Gf
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP

# Joint poses for opposite index pads at the ends of the folded frame.
# fmt: off
PINCH = np.array([
    [1.3801038, -1.3744712, -1.0192628, -1.5799977, -0.8329485, 0.5623998, 0.6395407,
     0.5, 1.2, 0.4, 0.4, 0.4, 0.059333, 0.0426277, 0.3740449, 0.2289214,
     0, 1.4, 1.4, 1, 0, 1.4, 1.4, 1, 0.0623483, 1.4054063, 1.4029685, 1.0010472],
    [1.3462638, -1.3691658, -1.0436349, -1.5437764, -0.8609856, 0.6121023, 0.5559601,
     0.5, 1.2, 0.4, 0.4, 0.4, 0.0416105, -0.0356146, 0.2672622, 0.348533,
     0, 1.4, 1.4, 1, 0, 1.4, 1.4, 1, 0.0702102, 1.4185732, 1.4003606, 1.0001479],
])
# fmt: on


class Glasses:
    actions = ("Fold Temples", "Lift & Place")
    targets = ("Both temples", "frame")

    def __init__(self, sim):
        self.obj = sim.view.create_articulation_view("/glasses/body_8")
        root = sim.stage.GetPrimAtPath("/World/Objects/object_0_glasses")
        self.origin = np.array(root.GetAttribute("xformOp:translate").Get())
        self.scale = np.array(root.GetAttribute("xformOp:scale").Get())
        links = self.obj.shared_metatype.link_names
        self.parts = [root.GetChild("Model").GetChild(n) for n in links]
        pads = [f"{BODY}/{side}_index_DIP_Link" for side in ("left", "right")]
        # Frame first, then the temples on the robot's left and right.
        self.contact = sim.view.create_rigid_contact_view(
            ["/glasses/body_8", "/glasses/leg2_6", "/glasses/leg1_7"], [pads] * 3
        )
        self.peaks = np.zeros(3)

    def before_step(self):
        self.forces = np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)
        self.peaks = np.maximum(self.peaks, self.forces.sum(axis=1))

    def show(self):
        for part, pose in zip(self.parts, self.obj.get_link_transforms()[0]):
            xyz = (pose[:3] - self.origin) / self.scale
            angles = Rotation.from_quat(pose[3:]).as_euler("xyz", degrees=True)
            part.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*xyz.tolist()))
            part.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(*angles.tolist()))

    def run(self, sim, index):
        if index == 0:
            yield from self.fold(sim)
        else:
            yield from self.lift(sim)
        for _ in range(30):
            yield sim.step(sim.home, "Checking release")
            velocity = self.obj.get_root_velocities()[0]
            if (
                np.max(abs(self.obj.get_dof_positions()[0])) >= 0.18
                or np.max(abs(self.obj.get_dof_velocities()[0])) >= 0.15
                or np.linalg.norm(velocity[:3]) >= 0.025
                or np.linalg.norm(velocity[3:]) >= 0.15
                or abs(self.obj.get_root_transforms()[0, 2] - 0.840) > 0.01
                or self.forces.sum() > 0.1
            ):
                raise RuntimeError("Glasses did not settle folded")

    def fold(self, sim):
        initial = self.obj.get_dof_positions()[0].copy()
        # The pads sweep inward along both temple arcs. The frame stays free to
        # rock onto the table as the ends of the temples lose their support.
        contact = sim.point([[-0.087, 0.65, 0.847], [0.075, 0.65, 0.847]])
        outside = np.array([[-0.034, 0, 0], [0.034, 0, 0]])
        yield from sim.move(sim.shift(contact, outside + [0, 0, 0.082]), 120, "Approaching")
        yield from sim.move(sim.shift(contact, outside), 96, "Lowering")
        yield from sim.move(contact, 55, "Engaging temples")

        def arc(a):
            return Rotation.from_euler("z", a).apply(
                [[0.042, 0.012, 0.003], [-0.042, 0.012, 0.003]]
            )

        for t in np.linspace(0, 0.69, 115):
            yield sim.step(sim.shift(contact, arc(initial * (1 - t)) - arc(initial)), "Folding")
        yield from sim.translate([0, 0, 0.088], 60, "Withdrawing")
        yield from sim.move(sim.home, 120, "Returning home")
        if np.any(abs(self.obj.get_dof_positions()[0] - initial) < 1.0) or np.any(
            self.peaks[1:] <= 0.1
        ):
            raise RuntimeError("A temple was missed")

    def grip(self, sim):
        # The two ends rest at different heights on the folded temples.
        outside = sim.shift(PINCH, [[-0.036, 0, -0.011], [0.036, 0, -0.004]])
        yield from sim.move(sim.shift(outside, [0, 0, 0.085]), 125, "Approaching")
        yield from sim.move(outside, 80, "Lowering")
        inward = np.array([[0.043, 0, 0], [-0.043, 0, 0]])
        yield from sim.translate(inward, 68, "Gripping frame")
        if self.forces[0].min() < 0.1:
            raise RuntimeError("Grip missed")
        return inward

    def lift(self, sim):
        inward = yield from self.grip(sim)
        yield from sim.translate([0, 0, 0.065], 70, "Lifting")
        for _ in range(28):
            yield sim.step(sim.target, "Holding")
            if self.obj.get_root_transforms()[0, 2] < 0.881 or self.forces[0].min() < 0.1:
                raise RuntimeError("Frame slipped")
        yield from sim.translate([0, 0, -0.065], 70, "Setting down")
        yield from sim.translate(-inward, 68, "Releasing")
        yield from sim.translate([0, 0, 0.085], 66, "Withdrawing")
        yield from sim.move(sim.home, 120, "Returning home")
