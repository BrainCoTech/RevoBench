"""Serve two loaves by squeezing the arms of a free pair of bakery tongs."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose
from .pipette import ZERO

# Thumb on the near arm, four individually spaced pads on the far arm.
# The palm clears the wood throughout the entire stroke.
ARM = [1.6178656, -0.8488071, -1.5753373, -1.6027857, -0.7202907, -0.0222088, -0.4025332]
# fmt: off
OPEN = np.array([
    1.776254, 1.4257, -0.048641, 0.988392, 0.149072,
    -0.002701, 0.506412, 0.21987, 0.97351,
    -0.004398, 0.40983, 0.66843, 0.795854,
    -0.005095, 0.456802, 0.473051, 0.886595,
    -0.006144, 0.562053, 0.01045, 0.888569,
])
WRAP = np.array([
    1.792314, 1.422808, 0.281688, 0.84077, -0.003242,
    0.017381, 0.610962, 0.365174, 0.988392,
    0.00268, 0.54936, 0.79358, 0.707267,
    -0.014139, 0.5798, 0.613311, 0.830426,
    -0.025983, 0.651642, 0.130174, 1.009053,
])
SQUEEZE = np.array([
    1.801266, 1.418298, 0.565254, 0.596271, -0.090308,
    0.029437, 0.669474, 0.41565, 0.96217,
    0.009016, 0.653766, 0.825937, 0.639756,
    -0.024428, 0.700153, 0.666124, 0.754833,
    -0.051766, 0.757921, 0.233716, 0.99526,
])
# fmt: on
TRAY_X = -0.109
TRAY_Z = 0.841
LOAF_WEIGHT = 0.038 * 9.81
APPROACH = np.array([0.088, 0.0, 0.0])


class BakeryTongs:
    actions = ("Pick Up Tongs", "First Loaf", "Second Loaf", "Return Tongs")
    target = "fingers_arm"

    def __init__(self, sim):
        sim.set_hand_friction(0.95, 0.85)
        self.tool = sim.view.create_articulation_view("/Tongs/palm")
        if self.tool.shared_metatype.fixed_base:
            raise RuntimeError("The tongs must lift freely from the stand")
        self.links = self.tool.shared_metatype.link_names
        self.order = [self.links.index(s) for s in ["palm", "fingers"]]
        self.rack = self.pose()[:3].copy()
        self.loaves = sim.view.create_rigid_body_view("/loaf_*")
        self.ids = np.argsort(self.loaves.prim_paths)
        self.slots = self.bread()
        tips = [BODY + "/" + n for n in sim.meta.link_names if n.startswith("right_")]
        self.thumb = [k for k, p in enumerate(tips) if "right_thumb_" in p]
        self.digits = [
            k
            for k, p in enumerate(tips)
            if any(f"right_{f}_" in p for f in ("index", "middle", "ring", "little"))
        ]
        self.pads = [
            tips.index(f"{BODY}/right_{digit}_DIP_Link")
            for digit in ("index", "middle", "ring", "little")
        ]
        paths = ["/Tongs/palm", "/Tongs/fingers"]
        self.contact = sim.view.create_rigid_contact_view(paths, [tips] * 2)
        self.forces = sim.view.create_rigid_contact_view(
            "/loaf_*", paths + ["/Counter/board", "/Counter/tray"]
        )
        obj = sim.stage.GetPrimAtPath("/World/Objects")
        self.arms = [obj.GetChild(n + "_arm") for n in self.links]
        self.models = [obj.GetChild(p[1:]) for p in self.loaves.prim_paths]

    def show(self):
        for obj, pose in zip(self.arms, self.tool.get_link_transforms()[0]):
            show_pose(obj, pose)
        for obj, pose in zip(self.models, self.loaves.get_transforms()):
            show_pose(obj, pose)

    def pose(self):
        return self.tool.get_root_transforms()[0].astype(float)

    def angle(self):
        return -np.degrees(self.tool.get_dof_positions()[0, 0])

    def load(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)

    def opposed(self):
        force = self.load()
        return force[0, self.thumb].sum() > 0.1 and force[1, self.digits].sum() > 0.1

    def center(self):
        poses = self.tool.get_link_transforms()[0, self.order].astype(float)
        return np.mean(
            poses[:, :3]
            + Rotation.from_quat(poses[:, 3:]).apply([[0.044, 0, -0.245], [-0.044, 0, -0.245]]),
            axis=0,
        )

    def fingers(self, sim, close):
        # Keep the wrist still. Flex each finger by a fraction of its full curl.
        q = sim.target.copy()
        q[1, 7:] = WRAP + close * (SQUEEZE - WRAP)
        return q

    def grasp(self, sim):
        seed = sim.home.copy()
        seed[1] = [*ARM, *OPEN]
        side = sim.shift(seed, [ZERO, APPROACH + [0.0025, 0, 0]])
        high = sim.shift(side, [ZERO, [0, 0, 0.125]])
        yield from sim.move(high, 101, "Reach")
        yield from sim.move(side, 50, "Approach")
        yield from sim.translate([ZERO, -APPROACH], 58, "Align")
        yield from sim.move(self.fingers(sim, 0), 54, "Wrap")
        yield from sim.move(sim.target, 20, "Hold")
        yield from sim.translate([ZERO, [0, 0, 0.136]], 74, "Lift")
        yield from sim.move(sim.target, 25, "Steady")
        if not (self.pose()[2] > self.rack[2] + 0.11 and self.angle() < 2.5 and self.opposed()):
            raise RuntimeError("Could not lift the open tongs between thumb and fingers")

    def place(self, sim, goal, ticks, label):
        # Correct around the measured jaw midpoint, keeping the bisector vertical.
        mid = self.center()
        palm = sim.palms(sim.target)[1, :3, 3]
        upright = (
            Rotation.from_euler("z", -90, degrees=True)
            * (
                Rotation.from_quat(self.pose()[3:])
                * Rotation.from_euler("y", -0.5 * self.angle(), degrees=True)
            ).inv()
        )
        d = goal + upright.apply(palm - mid) - palm
        q = sim.shift(sim.target, [ZERO, d], [ZERO, upright.as_rotvec()])
        yield from sim.move(q, ticks, label)
        yield from sim.move(sim.target, 9, label)

    def bread(self):
        return self.loaves.get_transforms()[self.ids, :3].astype(float)

    def supports(self):
        """Normal loads in N from both jaws, the board and the serving tray."""
        return np.linalg.norm(self.forces.get_contact_force_matrix(STEP), axis=-1)[self.ids]

    def check(self, count):
        goal = self.slots.copy()
        goal[:count, 0] = TRAY_X
        goal[:count, 2] = TRAY_Z
        expected = np.zeros((2, 4))
        expected[:count, 3] = LOAF_WEIGHT
        expected[count:, 2] = LOAF_WEIGHT
        poses = self.loaves.get_transforms()[self.ids]
        velocity = self.loaves.get_velocities()
        if not (
            np.allclose(self.supports(), expected, atol=0.025)
            and np.all(np.linalg.norm(poses[:, :2] - goal[:, :2], axis=1) < 0.022)
            and np.allclose(poses[:, 2], goal[:, 2], atol=0.002)
            and np.all(np.linalg.norm(poses[:, 3:5], axis=1) < 0.05)
            and np.all(np.linalg.norm(velocity[:, :3], axis=1) < 0.01)
            and np.all(np.linalg.norm(velocity[:, 3:], axis=1) < 0.1)
        ):
            raise RuntimeError("Bread must rest flat and clear of the jaws in its own spot")

    def transfer(self, sim, i):
        self.check(i)
        x, y, z = self.bread()[i]
        dest = TRAY_X
        yield from self.place(sim, [x, y, 1.003], 88, "Over board")
        yield from self.place(sim, [x, y, z + 0.053], 52, "Lower")
        yield from self.place(sim, [x, y, z + 0.021], 31, "Line up")
        opening = self.angle()
        # Stop closing as soon as both sides have seated against the crust.
        for label in sim.move(self.fingers(sim, 1), 65, "Squeeze"):
            yield label
            if self.supports()[i, :2].min() > 0.75:
                break
        yield from sim.move(sim.target, 18, "Pinch")
        if not (
            self.opposed() and self.angle() > opening + 0.55 and self.supports()[i, :2].min() > 0.05
        ):
            raise RuntimeError("Failed to pinch the loaf with both jaws")
        closed = self.angle()
        # Clear the board before correcting for the roll of the free hinge.
        yield from sim.translate([ZERO, [0, 0, 0.018]], 32, "Raise")
        yield from self.place(sim, [x, y, 0.981], 53, "Raise")
        held = 0
        for label in self.place(sim, [dest, y, 0.981], 84, "Transfer"):
            contact = self.supports()[i]
            if self.bread()[i, 2] < z + 0.06 or contact[2:].max() > 0.01:
                raise RuntimeError("Loaf lost clearance during transfer")
            if (
                self.opposed()
                and self.load()[1, self.pads].min() > 0.05
                and contact[:2].min() > 0.05
            ):
                held += 1
            yield label
        if held < 75:
            raise RuntimeError("Lost the pinch during transfer")
        yield from self.place(sim, [dest, y, 0.889], 46, "Lower to tray")
        # Finish vertically, using the measured bottom of the loaf. Unload
        # the jaws onto the paper before letting the spring reopen them.
        drop = self.bread()[i, 2] - TRAY_Z
        yield from sim.translate([ZERO, [0, 0, -drop]], 37, "Seat loaf")
        yield from sim.move(sim.target, 14, "Seat loaf")
        yield from sim.move(self.fingers(sim, 0), 66, "Release")
        yield from sim.move(sim.target, 21, "Relax")
        if not self.angle() < closed - 0.5:
            raise RuntimeError("Spring did not reopen the jaws")
        yield from self.place(sim, [dest, y, 0.99], 54, "Clear")
        self.check(i + 1)

    def park(self, sim):
        yield from self.place(sim, [0.116, 0.510, 1.006], 86, "Return")
        yield from self.place(sim, [0.285, 0.510, 0.993], 82, "Above rack")
        yield from self.place(sim, [0.285, 0.510, 0.892], 61, "Line up rack")
        yield from self.place(sim, [0.285, 0.510, 0.860], 34, "Dock")
        q = sim.target.copy()
        q[1, 7:] = OPEN
        yield from sim.move(q, 56, "Let go")
        yield from sim.translate([ZERO, APPROACH], 62, "Withdraw")
        yield from sim.translate([ZERO, [0.0, 0.0, 0.12]], 44, "Back")
        yield from sim.move(sim.home, 100, "Home")
        for label in sim.move(sim.home, 30, "Check"):
            self.check(2)
            if not (
                np.linalg.norm(self.pose()[:3] - self.rack) < 0.012
                and abs(self.angle()) < 0.5
                and self.load().max() < 0.01
            ):
                raise RuntimeError("Tongs must be open and released in the stand")
            yield label

    def run(self, sim, index):
        if index == 0:
            yield from self.grasp(sim)
        elif index < 3:
            yield from self.transfer(sim, index - 1)
        else:
            yield from self.park(sim)
