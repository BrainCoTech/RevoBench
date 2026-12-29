"""Open the upper fridge door by hooking the vertical pull with the right hand."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

PALM = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]])
HANDLE = np.array([-0.545, -0.1105, 1.110])
# The thumb stays outside the pull while the fingertips enter the 39 mm gap.
# fmt: off
HOOK = np.array([
    1.21, 0.86, 0.37, 0.43, 0.24,
    0, 0.19, 1.13, 0.55,
    0, 0.32, 1.22, 0.49,
    0, 0.29, 1.21, 0.49,
    0, 0.12, 1.12, 0.57,
])
GRASP = np.array([
    1.40, 1.26, 0.70, 0.49, 0.22,
    0, 0.33, 1.29, 0.60,
    0, 0.44, 1.31, 0.60,
    0, 0.38, 1.31, 0.61,
    0, 0.21, 1.16, 0.55,
])
# fmt: on
GRIP = np.array([0.044, -0.139, 0.0])


class OpenFridge:
    actions = ("Open Fridge",)
    target = "door"
    handle = HANDLE

    def __init__(self, sim):
        sim.set_hand_friction(0.95, 0.85)
        self.model = sim.stage.GetPrimAtPath("/World/Objects/door")
        self.door = sim.view.create_rigid_body_view("/Door")
        self.pivot = self.pose()[:3].copy()
        self.closed = Rotation.from_quat(self.pose()[3:])
        fingers = [
            f"{BODY}/right_{f}_{j}_Link"
            for f in ("thumb", "index", "middle", "ring", "little")
            for j in ("MCP", "PIP", "DIP")
        ]
        self.contact = sim.view.create_rigid_contact_view(
            ["/Door"], [fingers], max_contact_data_count=256
        )

    def pose(self):
        return self.door.get_transforms()[0]

    def show(self):
        show_pose(self.model, self.pose())

    def angle(self):
        return (Rotation.from_quat(self.pose()[3:]) * self.closed.inv()).as_rotvec(degrees=True)[2]

    def grip_forces(self):
        # Count only finger contacts on the bar, excluding the door and brackets.
        force, points, _, _, counts, starts = self.contact.get_contact_data(STEP)
        if not counts.any():
            return np.zeros(5)
        pose = self.pose()
        local = Rotation.from_quat(pose[3:]).inv().apply(points - pose[:3]) - self.handle
        near = (np.linalg.norm(local[:, :2], axis=1) < 0.015) & (abs(local[:, 2]) < 0.111)
        forces = np.where(near, abs(force.ravel()), 0.0)
        return (
            np.array([forces[k : k + n].sum() for k, n in zip(starts.ravel(), counts.ravel())])
            .reshape(5, 3)
            .sum(axis=1)
        )

    def released(self, *, closed=False):
        return (
            (abs(self.angle()) < 3 if closed else self.angle() >= 50)
            and np.linalg.norm(self.door.get_velocities()[0, 3:]) < 0.03
            and np.linalg.norm(self.contact.get_contact_force_matrix(STEP)) < 0.05
        )

    def reach(self, sim, angle, offset, fingers=HOOK, seed=None):
        if seed is None:
            seed = sim.target
        turn = Rotation.from_euler("z", angle, degrees=True) * self.closed
        goal = self.pivot + turn.apply(self.handle + offset)
        hand = sim.palms(seed)[1]
        rotation = Rotation.from_matrix(turn.as_matrix() @ PALM @ hand[:3, :3].T)
        q = sim.shift(seed, [[0] * 3, goal - hand[:3, 3]], [[0] * 3, rotation.as_rotvec()])
        q[1, 7:] = fingers
        return q

    def pull(self, sim, degrees, ticks, grasp=GRASP):
        self.pull_frames = 0
        self.contact_angle = 0.0
        for t in np.arange(1, ticks + 1) / ticks:
            angle = degrees * t * t * (3 - 2 * t)
            yield sim.step(self.reach(sim, angle, GRIP, grasp), "Pulling")
            if np.count_nonzero(self.grip_forces() > 0.1) >= 2:
                self.pull_frames += 1
                self.contact_angle = max(self.contact_angle, self.angle())
        if self.pull_frames < 40 or self.contact_angle < degrees - 15:
            raise RuntimeError("Lost contact with the handle")

    def run(self, sim, index):
        rest = sim.shift(
            sim.home, [[0.00, -0.19, -0.28], [0.06, -0.30, -0.22]], [[-1.17, 0, 0]] * 2
        )
        ready = self.reach(sim, 0, [0.124, -0.178, 0])
        ready[0] = rest[0]
        yield from sim.move(ready, 67, "Reaching")
        yield from sim.move(self.reach(sim, 0, [0.106, -0.139, 0]), 22, "Aligning")
        yield from sim.move(self.reach(sim, 0, [0.044, -0.134, 0]), 28, "Hooking")
        # Keep the middle knuckle behind the handle as the thumb lets go.
        grasp = GRASP.copy()
        grasp[2] = 0.60
        grasp[10] = 0.565
        yield from sim.move(self.reach(sim, 0, GRIP, grasp), 22, "Gripping")
        yield from self.pull(sim, 60, 114, grasp)
        yield from sim.move(self.reach(sim, 60, [0.060, -0.139, 0]), 20, "Releasing")
        yield from sim.move(self.reach(sim, 60, [0.113, -0.144, 0]), 27, "Clearing")
        yield from sim.move(self.reach(sim, 60, [0.118, -0.184, 0]), 28, "Withdrawing")
        yield from sim.move(rest, 70, "Lowering arm")
        yield from sim.move(rest, 28, "Checking")
        if not self.released():
            raise RuntimeError("Door did not stay open after release")
