"""Pick up a free charger and seat its two blades using measured object pose."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose


class Charger:
    actions = ("Plug In",)
    target = "charger"
    socket = np.array([-0.04, 0.54, 0.9495])
    heading = Rotation.from_euler("z", 90, degrees=True)

    def __init__(self, sim):
        self.obj = sim.stage.GetPrimAtPath("/World/Objects/charger")
        self.body = sim.view.create_rigid_body_view("/charger")
        fingers = [f"{BODY}/left_{f}_DIP_Link" for f in ("thumb", "index", "middle")]
        self.contact = sim.view.create_rigid_contact_view("/charger", [*fingers, "/receptacle"])

    def show(self):
        show_pose(self.obj, self.body.get_transforms()[0])

    def pose(self):
        pose = self.body.get_transforms()[0]
        return pose[:3].copy(), Rotation.from_quat(pose[3:])

    def forces(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP)[0], axis=1)

    def align(self, sim, target, ticks, label):
        pos, turn = self.pose()
        adjust = self.heading * turn.inv()
        palm = sim.palms(sim.target)[0, :3, 3]
        delta = target - pos + adjust.apply(palm - pos) - (palm - pos)
        goal = sim.shift(sim.target, [delta, np.zeros(3)], [adjust.as_rotvec(), np.zeros(3)])
        for status in sim.move(goal, ticks, label):
            if self.forces()[-1] > 8.0:
                raise RuntimeError("Plug blocked")
            yield status

    def inserted(self, settled=None):
        pos, turn = self.pose()
        if settled is not None and abs(pos - settled).max() > 0.001:
            return False
        # For each blade, test the four long edges at the face and at the tip.
        direction = turn.apply([1, 0, 0])
        if direction[1] < 0.98:
            return False
        for y in (-0.0175, 0.0175):
            corners = [[0.04, y + dy, z] for dy in (-0.001875, 0.001875) for z in (-0.008, 0.008)]
            tips = pos - self.socket + turn.apply(corners)
            if tips[:, 1].min() < 0.028:
                return False
            entry = tips - tips[:, 1:2] * direction / direction[1]
            points = np.vstack((entry, tips))
            # The slots have a half-width of 3.125 mm and 0.5 mm contact tolerance.
            if abs(points[:, 0] + y).max() > 0.003625 or abs(points[:, 2]).max() > 0.00975:
                return False
        return True

    def run(self, sim, index):
        # Keep the left elbow in front of the torso throughout the carry.
        grip = sim.home.copy()
        # fmt: off
        grip[0] = [
            3.055802, 1.932746, -1.643062, -2.178982, -2.5248, -0.307589, 1.55,
            0.50324, 0.868235, -0.070992, 0.677146, 1.059257,
            -0.13, 0.455359, 0.914199, 1.321107,
            -0.06, 0.824385, 1.352499, 0.606944,
            0, 1.3, 1.3, 0.8,
            0, 1.3, 1.3, 0.8,
        ]
        # fmt: on
        opened = grip.copy()
        # fmt: off
        opened[0, 7:20] = [
            0.509695, 0.823724, -0.007581, 0.41237, 0.46111,
            -0.13, 0.421334, 0.591331, 0.913885,
            -0.16, 0.610663, 1.265609, 0.671787,
        ]
        # fmt: on
        hover = sim.shift(opened, [[0, 0, 0.087], [0, 0, 0]])
        yield from sim.move(hover, 200, "Approaching")
        yield from sim.move(opened, 70, "Lowering hand")
        yield from sim.move(grip, 64, "Grasping")
        yield from sim.move(grip, 14, "Grasping")
        if self.forces()[:3].min() < 0.04:
            raise RuntimeError("Grip missed")
        lift = sim.shift(grip, [[0.023, 0.035, 0.095], [0, 0, 0]])
        yield from sim.move(lift, 72, "Lifting")
        if self.pose()[0][2] < 0.91:
            raise RuntimeError("Charger slipped")
        yield from self.align(sim, np.array([-0.15, 0.435, 0.9495]), 74, "Carrying")
        yield from self.align(sim, self.socket - [0, 0.07, 0], 84, "Aligning")
        retreat = sim.target.copy()
        retreat[0, 7:] = opened[0, 7:]
        for _ in range(3):
            yield from self.align(sim, self.socket - [0, 0.045, 0], 38, "Aligning")
        for gap in (0.035, 0.025, 0.015, 0.005):
            yield from self.align(sim, self.socket - [0, gap, 0], 24, "Inserting")
        if not self.inserted():
            raise RuntimeError("Plug misaligned")
        release = sim.target.copy()
        release[0, 7:] = opened[0, 7:]
        yield from sim.move(release, 68, "Releasing")
        yield from sim.move(retreat, 72, "Withdrawing")
        yield from sim.move(hover, 110, "Clearing socket")
        yield from sim.move(sim.home, 200, "Returning home")
        settled = self.pose()[0]
        for _ in range(120):
            yield sim.step(sim.home, "Checking plug")
            speed = np.linalg.norm(self.body.get_velocities()[0, :3])
            if not self.inserted(settled) or self.forces()[:3].sum() > 0.05 or speed > 0.01:
                raise RuntimeError("Plug moved")
