"""Stack the cube, then the cylinder, with an opposed right-hand pinch."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

# Nominal thumb/index pinch centered at (0.150, 0.565, 0.868) in world coordinates.
ARM = (1.23213, -1.20117, -1.11162, -1.55102, 0.90271, 0.37015, -0.56560)
OPEN = (1.46846, 1.4267, 0.11473, 0.59471, 0.33061, -0.1735, 0.46313, 0.05924, 1.01282)
GRIP = (1.47414, 1.42668, 0.66090, 0.38210, 0.01069, -0.1735, 0.69369, 0.43753, 0.76270)
# fmt: off
CURL = (
    0.00377, 1.29628, 1.21367, 1.13666,
    0.02827, 1.53772, 1.08827, 1.08919,
    0.1735, 1.582, 1.46269, 1.12,
)
# fmt: on


class Stack:
    actions = ("Stack Cube", "Add Cylinder")
    targets = ("object_1_primitive_cube", "object_2_primitive_cylinder")
    target = targets[0]

    def __init__(self, sim):
        names = ("object_0_primitive_cube", *self.targets)
        self.blocks = [sim.view.create_rigid_body_view("/" + name) for name in names]
        self.models = [sim.stage.GetPrimAtPath("/World/Objects/" + name) for name in names]
        tips = [f"{BODY}/right_{finger}_DIP_Link" for finger in ("thumb", "index")]
        self.contact = sim.view.create_rigid_contact_view(tips, [["/" + n for n in names]] * 2)
        self.ready = sim.home.copy()
        self.ready[1] = (*ARM, *OPEN, *CURL)

    def show(self):
        for model, block in zip(self.models, self.blocks):
            show_pose(model, block.get_transforms()[0])

    def force(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)

    def stable(self, index):
        # Check both support surfaces after the cylinder lands.
        poses = np.array([obj.get_transforms()[0] for obj in self.blocks[: index + 2]])
        velocities = np.array([obj.get_velocities()[0] for obj in self.blocks[: index + 2]])
        delta = np.diff(poses[:, :3], axis=0)
        vertical = Rotation.from_quat(poses[:, 3:]).as_matrix()[:, 2]
        extent = 0.03 * np.abs(vertical).sum(axis=1)
        if index:
            extent[2] = 0.035 * abs(vertical[2, 2]) + 0.028 * np.linalg.norm(vertical[2, :2])
        return (
            np.linalg.norm(poses[0, :2] - [0.05, 0.63]) < 0.03
            and np.linalg.norm(delta[:, :2], axis=1).max() < 0.012
            and np.abs(delta[:, 2] - extent[:-1] - extent[1:]).max() < 0.006
            and vertical[:, 2].min() > np.cos(np.deg2rad(12))
            and np.linalg.norm(velocities[:, :3], axis=1).max() < 0.025
            and np.linalg.norm(velocities[:, 3:], axis=1).max() < 0.15
            and self.force().sum() < 0.15
        )

    def run(self, sim, index):
        if index and not self.stable(0):
            raise RuntimeError("Cube not stacked")
        base, block = self.blocks[index : index + 2]
        start = block.get_transforms()[0, :3].copy()
        height = (0.03, 0.035)[index]
        # Pinch 14 mm below the top edge so both pads stay on the side walls.
        contact = start + [0, 0, height - 0.014]
        travel = 0.123 + index * 0.06

        def pose(point, pinch=False):
            q = sim.shift(self.ready, np.array([np.zeros(3), point - [0.15, 0.565, 0.868]]))
            if pinch:
                q[1, 7:16] = GRIP
            return q

        yield from sim.move(pose(contact + [0, 0, 0.12]), 132, "Approaching")
        yield from sim.move(pose(contact), 86, "Lowering hand")
        yield from sim.move(pose(contact, True), 66, "Grasping")
        yield from sim.move(pose(contact + [0, 0, travel], True), 106, "Lifting")
        if block.get_transforms()[0, 2] - start[2] < 0.03 or self.force()[:, index + 1].min() < 0.1:
            raise RuntimeError("Grip slipped")

        above = contact + [0, 0, travel]
        above[:2] = base.get_transforms()[0, :2]
        yield from sim.move(pose(above, True), 108, "Moving over stack")
        if self.force()[:, index + 1].min() < 0.1:
            raise RuntimeError("Block slipped")
        # Correct any slip using the measured position above the current support.
        goal = base.get_transforms()[0, :3] + [0, 0, 0.03 + height + 0.002]
        drop = above + goal - block.get_transforms()[0, :3]
        yield from sim.move(pose(drop, True), 82, "Placing")
        yield from sim.move(pose(drop), 48, "Releasing")
        yield from sim.move(pose(drop + [0, 0, 0.09]), 66, "Withdrawing")
        yield from sim.move(sim.home, 132, "Returning home")
        for _ in range(30):
            yield sim.step(sim.home, "Checking stack")
            if not self.stable(index):
                raise RuntimeError("Stack unstable")
