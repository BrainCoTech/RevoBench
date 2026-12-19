"""Lift an upright drill, aim the chuck above the board and return the drill."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

# Palm approach, then the thumb and four fingers fitted to the scaled handle.
OPEN = (
    (2.036292, -1.70569, -1.66418, -2.165178, -0.212637, 0.515802, 0.834665),
    (1.86736, 1.42769, 0.00971, 0.522087, 0.290879),
    (-0.17449, 0.390678, 0.250832, 0.856094),
    (0.136465, -0.031588, 1.494139, 0.533123),
    (0.013164, 0.17058, 0.636727, 1.21202),
    (-0.042548, 0.150395, 0.327861, 0.791144),
)
WRAP = (
    (1.471536, -1.668649, -1.684505, -1.666987, -0.202938, 0.568378, 0.867828),
    (1.836619, 1.42769, 0.070155, 1.055604, -0.15999),
    (-0.17449, 0.564752, 0.363554, 0.716994),
    (0.33847, 0.253905, 1.60009, 0.119003),
    (0.127743, 0.171326, 1.338281, 0.333116),
    (0.024792, 0.148912, 0.949178, 0.267523),
)
CLOSED = (
    (1.47494, -1.659639, -1.675026, -1.661233, -0.189928, 0.554009, 0.867116),
    (1.830494, 1.42769, 0.12791, 1.026246, -0.15999),
    (-0.17449, 1.018886, 0.625663, -0.296588),
    (0.300319, 0.343437, 1.60009, 0.050948),
    (0.126898, 0.265932, 1.334489, 0.268002),
    (0.013485, 0.232089, 0.926518, 0.29285),
)
# Oppose the thumb with all four pads before rotating the heavy end.
SUPPORT = (
    CLOSED[0],
    (1.830494, 1.42769, 0.30791, 1.026246, -0.15999),
    (0.52359, 1.243696, 0.689379, -0.263448),
    (0.06416, 1.002914, 1.227612, -0.14284),
    (-0.138859, 0.833632, 1.034441, 0.063243),
    (-0.239593, 0.576997, 0.580241, 0.046582),
)
UP = (1.409237, -1.700608, -1.667243, -2.104803, -0.255896, 1.04719, 1.025283)
ABOVE = (0.232544, -1.126975, -0.427067, -1.393598, 0.741941, 0.42321, -0.969407)
CHUCK = np.array([-0.18, 0.102, 0.03])
DOWN = np.array([0, 0, -1])
COS_10 = np.cos(np.radians(10))


def forces(sensor):
    return np.linalg.norm(sensor.get_contact_force_matrix(STEP)[0], axis=-1)


class PowerDrill:
    actions = ("Pick Up Drill", "Align", "Put Back")
    target = "power_drill"

    def __init__(self, sim):
        self.obj = sim.stage.GetPrimAtPath("/World/Objects/power_drill")
        self.drill = sim.view.create_rigid_body_view("/power_drill")
        self.start = self.pose()[0]
        board = sim.view.create_rigid_body_view("/drill_board")
        self.goal = board.get_transforms()[0, :3] + [0, 0, 0.055]
        self.palm = sim.meta.link_names.index("left_hand_base_link")
        arm = [
            f"{BODY}/{n}" for n in sim.meta.link_names if n.startswith("left_") or n.endswith("_L")
        ]
        tips = [
            f"{BODY}/left_{finger}_{seg}_Link"
            for finger in ("thumb", "index", "middle", "ring", "little")
            for seg in ("MCP", "PIP", "DIP")
        ]
        self.grip = sim.view.create_rigid_contact_view("/power_drill", tips)
        self.board = sim.view.create_rigid_contact_view("/drill_board", ["/power_drill", *arm])
        self.table = sim.view.create_rigid_contact_view("/Table", arm)

    def pose(self):
        pose = self.drill.get_transforms()[0]
        return pose[:3].copy(), Rotation.from_quat(pose[3:])

    def show(self):
        show_pose(self.obj, self.drill.get_transforms()[0])

    def before_step(self):
        if not (forces(self.board).max() < 0.1 and forces(self.table).max() < 0.5):
            raise RuntimeError("Board or arm contact")

    def check_grip(self):
        grip = forces(self.grip).reshape(5, 3).sum(axis=1)
        if not (
            self.pose()[0][2] - self.start[2] > 0.075 and grip[0] > 0.5 and grip[1:3].max() > 0.5
        ):
            raise RuntimeError("Drill slipped")

    def pickup(self, sim):
        # Draw the fingers clear of the chuck before opening around the handle.
        high = sim.shift(sim.home, [[0, -0.06, 0.03], [0, 0, 0]])
        yield from sim.move(high, 60, "Raising hand")
        opened = sim.home.copy()
        opened[0] = np.concatenate(OPEN)
        yield from sim.move(opened, 110, "Reaching")
        self.rest, self.upright = self.pose()
        yield from sim.translate([[0, 0.16, 0], [0, 0, 0]], 140, "Approaching handle")
        for shape, ticks, label in (
            (WRAP, 130, "Wrapping fingers"),
            (CLOSED, 80, "Grasping"),
            (SUPPORT, 85, "Securing grip"),
        ):
            q = sim.home.copy()
            q[0] = np.concatenate(shape)
            yield from sim.move(q, ticks, label)
        self.hover = sim.shift(q, [[0, 0, 0.045], [0, 0, 0]])
        self.up = q.copy()
        self.up[0, :7] = UP
        yield from sim.move(self.up, 190, "Lifting")
        yield from sim.move(self.up, 30, "Checking grip")
        self.check_grip()

    def correct(self, sim, point, target, turn, ticks, label):
        # Pivot around the measured tool point, accounting for grip slip.
        radius = sim.palms(sim.target)[0, :3, 3] - point
        delta = target - point + turn.apply(radius) - radius
        q = sim.shift(sim.target, [delta, [0, 0, 0]], [turn.as_rotvec(), [0, 0, 0]])
        yield from sim.move(q, ticks, label)

    def chuck(self):
        pos, rot = self.pose()
        return pos + rot.apply(CHUCK), rot.apply([-1, 0, 0])

    def align(self, sim):
        self.above = sim.target.copy()
        self.above[0, :7] = ABOVE
        yield from sim.move(self.above, 320, "Turning chuck down")
        self.check_grip()
        for _ in range(3):
            tip, axis = self.chuck()
            turn = Rotation.align_vectors(DOWN, axis)[0]
            yield from self.correct(sim, tip, self.goal, turn, 54, "Aligning")
        held = []
        for label in sim.move(sim.target, 120, "Checking alignment"):
            tip, axis = self.chuck()
            self.check_grip()
            if not (np.linalg.norm(tip - self.goal) < 0.015 and axis @ DOWN > COS_10):
                raise RuntimeError("Chuck missed board centre")
            held.append(tip)
            yield label
        if np.ptp(held, axis=0).max() >= 0.005:
            raise RuntimeError("Unsteady alignment")

    def put_back(self, sim):
        yield from sim.move(self.above, 80, "Clearing board")
        yield from sim.move(self.up, 320, "Returning upright")
        self.check_grip()
        yield from sim.move(self.hover, 115, "Lowering")
        for height in (0.042, 0.002):
            pos, rot = self.pose()
            goal = self.rest + [0, 0, height]
            yield from self.correct(sim, pos, goal, self.upright * rot.inv(), 100, "Setting down")
        release = sim.target.copy()
        release[0, 7:] = np.concatenate(OPEN[1:])
        release[0, 10] = 0  # Extend the thumb to clear the handle.
        yield from sim.move(release, 120, "Releasing")
        yield from sim.translate([[0, -0.16, 0], [0, 0, 0]], 145, "Withdrawing")
        rest = sim.target.copy()
        rest[0, 7:] = sim.home[0, 7:]
        yield from sim.move(rest, 80, "Relaxing fingers")
        placed = []
        for label in sim.move(rest, 120, "Checking release"):
            pos, rot = self.pose()
            palm = sim.hand.get_link_transforms()[0, self.palm, :3]
            if not (
                np.linalg.norm(pos[:2] - self.start[:2]) < 0.025
                and abs(pos[2] - self.start[2]) < 0.015
                and abs(pos[2] - self.rest[2]) < 0.015
                and rot.apply([0, 1, 0])[2] > COS_10
                and np.linalg.norm(self.drill.get_velocities()[0, :3]) < 0.02
                and forces(self.grip).sum() < 0.1
                and np.linalg.norm(pos - palm) > 0.2
            ):
                raise RuntimeError("Drill not released upright")
            placed.append(pos)
            yield label
        self.before_step()
        if np.ptp(placed, axis=0).max() >= 0.003:
            raise RuntimeError("Drill still moving")

    def run(self, sim, index):
        yield from (self.pickup, self.align, self.put_back)[index](sim)
