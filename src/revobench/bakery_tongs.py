"""Serve two loaves by squeezing the arms of a free pair of bakery tongs."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose
from .pipette import ARM, CLOSED, OPEN, ZERO

THUMB = [1.4, 0.25, 0.08, 1.0, 0.2]
OPPOSE = [1.30, 0.2, 0.54, 1.39, 1.12]
WRAP = [0.748, 0.791, 0.770, 0.684]
SQUEEZE = [0.88, 0.998, 0.995, 0.997]
TRAY_X = -0.109
TRAY_Z = 0.841
LOAF_WEIGHT = 0.038 * 9.81
APPROACH = np.array([0.095, 0.025, 0.0])


class BakeryTongs:
    actions = ("Pick Up Tongs", "First Loaf", "Second Loaf", "Return Tongs")
    target = "fingers_arm"

    def __init__(self, sim):
        sim.set_hand_friction(1.0, 0.9)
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
        f = np.repeat(np.array(WRAP) + close * (np.array(SQUEEZE) - WRAP), 4)
        q[1, 7:12] = np.array(OPPOSE) + np.array([0, 0.018, 0.046, 0.036, 0.16]) * close
        q[1, 12:] = (1 - f) * np.array(OPEN[5:]) + f * np.array(CLOSED[5:])
        return q

    def grasp(self, sim):
        seed = sim.home.copy()
        seed[1] = [*ARM, *THUMB, *OPEN[5:]]
        wrist = sim.palms(seed)[1, :3, 3]
        turn = Rotation.from_rotvec([0, 0, 0.57])
        shift = self.rack + turn.apply(wrist - [0.300, 0.510, 1.07505]) - wrist + [0, 0.001, 0]
        side = sim.shift(seed, [ZERO, shift + APPROACH], [ZERO, turn.as_rotvec()])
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
            Rotation.from_quat(self.pose()[3:])
            * Rotation.from_euler("y", -0.5 * self.angle(), degrees=True)
        ).inv()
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
        yield from self.place(sim, [x - 0.002, y, z + 0.053], 52, "Lower")
        yield from self.place(sim, [x - 0.002, y, z + 0.021], 31, "Line up")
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
        yield from self.place(sim, [x, y, 0.981], 53, "Raise")
        held = 0
        for label in self.place(sim, [dest, y, 0.981], 84, "Transfer"):
            contact = self.supports()[i]
            if self.bread()[i, 2] < z + 0.06 or contact[2:].max() > 0.01:
                raise RuntimeError("Loaf lost clearance during transfer")
            if self.opposed() and contact[:2].min() > 0.05:
                held += 1
            yield label
        if held < 75:
            raise RuntimeError("Lost the pinch during transfer")
        yield from self.place(sim, [dest, y, 0.864], 57, "Lower to tray")
        yield from sim.move(self.fingers(sim, 0), 47, "Release")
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
        q[1, 7:] = [*THUMB, *OPEN[5:]]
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
