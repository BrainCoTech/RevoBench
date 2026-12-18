"""Pinch the loose pen, pivot the wrist and place the capped end inside the holder."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose


class InsertPen:
    actions = ("Insert Pen",)
    target = "pen"

    def __init__(self, sim):
        self.pen = sim.view.create_rigid_body_view("/pen")
        self.holder = sim.view.create_rigid_body_view("/holder")
        self.obj = sim.stage.GetPrimAtPath("/World/Objects/pen")
        self.cup = sim.stage.GetPrimAtPath("/World/Objects/holder")
        tips = [f"{BODY}/right_{finger}_DIP_Link" for finger in ("thumb", "index")]
        self.contact = sim.view.create_rigid_contact_view("/pen", tips)
        materials = sim.hand.get_material_properties()
        materials[..., :2] = (1.2, 1.0)
        sim.hand.set_material_properties(materials, np.array([0], np.int32))

    def show(self):
        show_pose(self.obj, self.pen.get_transforms()[0])
        show_pose(self.cup, self.holder.get_transforms()[0])

    def forces(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP)[0], axis=-1)

    def point(self, x):
        # The shaft runs along the model's local X axis, offset from its origin.
        pose = self.pen.get_transforms()[0]
        return pose[:3] + Rotation.from_quat(pose[3:]).apply([x, -0.0002, 0.008])

    def turn(self, sim, holder):
        # Rotate the palm about the measured pinch point while carrying the pen.
        cap, grip = self.point(-0.0907), self.point(0.03)
        angle = -1.55
        # Stay short of the rim until the pen is upright and clear of the holder.
        travel = (
            holder + [0, -0.035, 0.145] - grip - Rotation.from_rotvec([0, angle, 0]).apply(cap - grip)
        )
        radius = sim.palms(sim.target)[1, :3, 3] - grip
        last = 0.0
        for t in np.arange(1, 153) / 152:
            u = t**3 * (10 + t * (6 * t - 15))
            delta = u - last
            last = u
            rotation = [0, angle * delta, 0]
            new = Rotation.from_rotvec(rotation).apply(radius)
            shift = travel * delta + new - radius
            q = sim.shift(sim.target, [[0, 0, 0], shift], [[0, 0, 0], rotation])
            radius = new
            yield sim.step(q, "Turning")

    def run(self, sim, index):
        # Right arm, thumb and index grasp postures fitted to the barrel and table.
        opened = sim.home.copy()
        opened[1, :7] = (1.94394, -1.49480, -1.44108, -2.10137, 1.60172, 0.17715, -0.66892)
        opened[1, 7:12] = (1.47650, 1.42669, 0.25301, -0.01208, 0.92609)
        opened[1, 12:16] = (-0.14903, 1.50357, -0.08810, 0.04839)
        opened[1, 16:] = (0, 1.37, 1.37, 1.32) * 3
        closed = opened.copy()
        closed[1, 7:12] = (1.47891, 1.42503, 0.30604, 0.01876, 0.96438)
        closed[1, 12:16] = (-0.17445, 1.55355, -0.08110, 0.15281)
        above = sim.shift(opened, [[0, 0, 0], [0, 0, 0.13]])
        yield from sim.move(above, 124, "Reaching")
        yield from sim.move(opened, 106, "Lowering")
        start = float(self.pen.get_transforms()[0, 2])
        yield from sim.move(closed, 80, "Grasping")
        yield from sim.move(closed, 30, "Holding")
        yield from sim.translate([[0, 0, 0], [0, 0, 0.095]], 84, "Lifting")
        yield from sim.translate([[0, 0, 0], [0.055, 0.016, 0.04]], 64, "Lifting")
        if self.pen.get_transforms()[0, 2] < start + 0.075 or self.forces().min() < 0.1:
            raise RuntimeError("Pen slipped")

        holder = self.holder.get_transforms()[0, :3].copy()
        yield from self.turn(sim, holder)
        yield from sim.move(sim.target, 22, "Steadying")
        # Both bodies are free. Correct the residual error after moving above the rim.
        for ticks in (54, 44):
            center = self.holder.get_transforms()[0, :3]
            offset = center + [0, 0, 0.15] - self.point(-0.0907)
            yield from sim.translate([[0, 0, 0], offset], ticks, "Aligning")
        yield from sim.translate([[0, 0, 0], [0, 0, -0.105]], 105, "Inserting")
        release = sim.target.copy()
        release[1, 7:12] = (1.47507, 1.42136, 0.20916, -0.04833, 0.78714)
        release[1, 12:16] = (-0.16866, 1.47455, -0.11650, -0.17399)
        yield from sim.move(release, 65, "Releasing")
        yield from sim.translate([[0, 0, 0], [0, 0, 0.11]], 84, "Withdrawing")

        # Verify the free pen stays upright inside the free holder for five seconds.
        initial = self.pen.get_transforms()[0].copy()
        for label in sim.move(sim.target, 305, "Settling"):
            pose = self.pen.get_transforms()[0]
            if np.linalg.norm(pose[:3] - initial[:3]) > 0.003 or abs(pose[3:] @ initial[3:]) < np.cos(
                0.02
            ):
                raise RuntimeError("Pen moved")
            yield label
        cup = self.holder.get_transforms()[0]
        local = Rotation.from_quat(cup[3:]).inv()
        bottom = local.apply(self.point(-0.0907) - cup[:3])
        axis = local.apply(self.point(0.0944) - self.point(-0.0907))
        if (
            not -0.003 < bottom[2] < 0.05
            or np.linalg.norm(bottom[:2]) >= 0.027
            or axis[2] / np.linalg.norm(axis) < np.cos(np.deg2rad(35))
            or self.forces().max() >= 0.05
        ):
            raise RuntimeError("Pen missed holder")
