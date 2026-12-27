"""Tripod grasps and measured alignment of the peg and pipette."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose


class _Insertion:
    fixture_limit = 0.1

    def __init__(self, sim):
        path = "/" + self.target
        self.tool = sim.view.create_rigid_body_view(path)
        self.obj = sim.stage.GetPrimAtPath("/World/Objects" + path)
        links = [
            f"{BODY}/{name}"
            for name in sim.meta.link_names
            if name.startswith("left_") or name.endswith("_L")
        ]
        self.grip = sim.view.create_rigid_contact_view(path, [*links, self.fixtures[0]])
        # The fixed bodies report contacts against every link, including the forearm.
        walls = ["/Table", *self.fixtures]
        self.clearance = sim.view.create_rigid_contact_view(walls, [links] * len(walls))
        self.fingers = [
            [links.index(f"{BODY}/left_{finger}_{part}_Link") for part in ("MCP", "PIP", "DIP")]
            for finger in ("thumb", "index", "middle")
        ]

    def show(self):
        show_pose(self.obj, self.tool.get_transforms()[0])

    def before_step(self):
        forces = np.linalg.norm(self.grip.get_contact_force_matrix(STEP)[0], axis=-1)
        walls = np.linalg.norm(self.clearance.get_contact_force_matrix(STEP), axis=-1)
        if not (walls[0].max() < 0.5 and walls[1:].max() < 0.1 and forces[-1] < self.fixture_limit):
            raise RuntimeError("Insertion path obstructed")
        self.forces = forces[:-1]

    def pose(self):
        pose = self.tool.get_transforms()[0]
        return pose[:3], Rotation.from_quat(pose[3:])

    def support(self):
        return self.forces[self.fingers].sum(axis=1)

    def pickup(self, sim, opened, closed):
        above = sim.shift(opened, [[0, 0, 0.12], [0, 0, 0]])
        yield from sim.move(above, 95, "Reaching")
        yield from sim.move(opened, 86, "Lowering")
        yield from sim.move(closed, 70, "Grasping")
        yield from sim.move(closed, 25, "Holding")
        if self.support().min() < 0.5:
            raise RuntimeError("Incomplete grasp")
        yield from sim.translate([[0, 0, 0.11], [0, 0, 0]], 84, "Lifting")
        yield from sim.move(sim.target, 40, "Steadying")
        if self.pose()[0][2] < 0.90:
            raise RuntimeError("Object slipped")

    def align(self, sim, center, goal, turn, ticks, label):
        # Rotate the wrist about the measured tool origin as the hand advances.
        radius = sim.palms(sim.target)[0, :3, 3] - center
        delta = goal - center + turn.apply(radius) - radius
        q = sim.shift(sim.target, [delta, [0, 0, 0]], [turn.as_rotvec(), [0, 0, 0]])
        yield from sim.move(q, ticks, label)
        yield from sim.move(sim.target, 16, "Steadying")


class InsertPeg(_Insertion):
    actions = ("Insert Peg",)
    target = "peg"
    fixtures = ("/hole",)

    def seated(self, center, rotation):
        # Clip the four long edges at the entrance and check both ends of the
        # inserted section against the 46 mm square bore, with 1 mm solver tolerance.
        tip = center + rotation.apply([[0.1, y, z] for y in (-0.02, 0.02) for z in (-0.02, 0.02)])
        axis = rotation.apply([1, 0, 0])
        if axis[1] < 0.95 or not 0.61 < tip[:, 1].max() < 0.75:
            return False
        mouth = tip - (tip[:, 1:2] - 0.55) * axis / axis[1]
        walls = np.vstack((tip, mouth))[:, [0, 2]] - [-0.05, 0.9235]
        return np.abs(walls).max() < 0.024 and self.forces.sum() < 0.05

    def run(self, sim, index):
        # Thumb opposes index and middle. Curl the spare fingers clear of the socket.
        opened = sim.home.copy()
        opened[0, :7] = (1.838585, -1.753607, -1.328925, -1.810157, 1.791237, 0.905106, -0.298114)
        opened[0, 7:12] = (0.662351, 0.824442, 0.401695, 0.423892, 0.356943)
        opened[0, 12:16] = (-0.1745, 0.620764, 0.459421, 0.758982)
        opened[0, 16:20] = (-0.271485, 0.793794, 0.961131, 0.678495)
        opened[0, 20:] = (0, 1.42, 1.43, 1.23) * 2
        closed = opened.copy()
        closed[0, 7:12] = (0.636993, 0.827044, 0.520174, 0.564851, 0.35914)
        closed[0, 12:16] = (-0.016471, 0.633787, 0.681223, 0.720741)
        closed[0, 16:20] = (0.193135, 0.943874, 0.903404, 0.621506)

        yield from self.pickup(sim, opened, closed)
        yield from sim.translate([[0, -0.05, -0.02], [0, 0, 0]], 42, "Clearing socket")
        turn = sim.target.copy()
        turn[0, :7] = (1.98014, -1.60009, -1.36472, -2.08224, -0.08087, 0.81378, -0.03722)
        yield from sim.move(turn, 146, "Turning")
        yield from sim.move(sim.target, 20, "Steadying")

        orientation = Rotation.from_euler("YZ", [-90, 90], degrees=True)
        for y, ticks in ((0.418, 38), (0.44, 32), (0.491, 48), (0.523, 55)):
            if y > 0.45:
                self.fixture_limit = 15
            center, rotation = self.pose()
            goal = [-0.05, y, 0.9235]
            label = "Inserting" if y > 0.45 else "Aligning"
            yield from self.align(sim, center, goal, orientation * rotation.inv(), ticks, label)

        release = sim.target.copy()
        release[0, 7:] = opened[0, 7:]
        yield from sim.move(release, 60, "Releasing")
        yield from sim.translate([[-0.09, 0, 0], [0, 0, 0]], 80, "Withdrawing")
        positions = []
        for label in sim.move(sim.target, 120, "Checking fit"):
            center, rotation = self.pose()
            if not self.seated(center, rotation):
                raise RuntimeError("Peg not seated")
            positions.append(center.copy())
            yield label
        self.before_step()
        if np.ptp(positions, axis=0).max() >= 0.002:
            raise RuntimeError("Peg moved after release")


class InsertPipette(_Insertion):
    actions = ("Insert Pipette",)
    target = "pipette"
    fixtures = ("/glassware", "/Stand", "/Rest0", "/Rest2")

    def run(self, sim, index):
        sim.set_hand_friction(1.2, 1.0)

        # The barrel points inward. Pinch its exposed end with the thumb toward the glass.
        opened = sim.home.copy()
        opened[0, :7] = (1.649254, -0.942546, -1.305743, -1.997714, 0.638395, 0.674118, -0.719567)
        opened[0, 7:12] = (1.631719, 1.423497, 0.371851, 0.003947, 0.646714)
        opened[0, 12:16] = (0.070662, 0.964723, 0.552356, 0.811464)
        opened[0, 16:20] = (0.138929, 0.837071, 1.20183, 0.354883)
        opened[0, 20:] = (0, 1.56, 1.55, 1.33) * 2
        closed = opened.copy()
        closed[0, 7:12] = (1.540961, 1.3325, 0.645, -0.13025, 0.671282)
        closed[0, 12:16] = (-0.015, 1.317, 0.342386, 0.429606)
        closed[0, 16:20] = (0.074948, 1.137, 0.960277, 0.209757)
        yield from self.pickup(sim, opened, closed)

        turn = sim.target.copy()
        turn[0, :7] = (1.160657, -1.117388, -1.074113, -1.554721, -0.988046, 0.067712, -0.05915)
        # Uncurl the two free fingers outside the rim while rolling the tip down.
        turn[0, 20:] = (0, 0.22, 0.55, 0.4, 0, 0.04, 0.46, 0.35)
        yield from sim.move(turn, 170, "Turning")
        yield from sim.move(sim.target, 25, "Steadying")
        for z, ticks in ((1.004, 55), (1.004, 30), (0.96, 44), (0.9083, 55), (0.9083, 28)):
            tip, rotation = self.pose()
            axis = rotation.apply([1, 0, 0])
            correction = Rotation.align_vectors([[0, 0, 1]], axis[None])[0]
            label = "Aligning" if z > 1 else "Inserting"
            yield from self.align(sim, tip, [-0.08, 0.55, z], correction, ticks, label)

        # The tip must remain 40–60 mm below the rim while all three pads support it.
        forces = []
        for label in sim.move(sim.target, 120, "Checking fit"):
            tip, rotation = self.pose()
            error = np.linalg.norm(tip[:2] - [-0.08, 0.55])
            upright = rotation.apply([1, 0, 0])[2] > np.cos(np.deg2rad(10))
            if not (upright and error < 0.01 and 0.04 < 0.9583 - tip[2] < 0.06):
                raise RuntimeError("Pipette missed opening")
            forces.append(self.support())
            yield label
        self.before_step()
        if np.mean(forces, axis=0).min() <= 0.02:
            raise RuntimeError("Pipette slipped")
