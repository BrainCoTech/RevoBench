"""Pick up a free pair of spring tongs and move steamed buns to a kitchen scale."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose
from .pipette import ARM, CLOSED, OPEN, ZERO
from .precision_weighing import TOLERANCE, ScaleTask

# Tray order, nearest the robot first. Only whole buns may be moved.
TARGETS = (12, 24, 36, 50)
LOADS = (0, *TARGETS)


class BunWeighing(ScaleTask):
    actions = ("Execute", "Add One", "Remove One")
    capacity = len(TARGETS)
    target = "handle"
    grams = 36
    hint = "Enter 12, 24, 36 or 50 g, then click Execute"

    @staticmethod
    def parse_grams(text):
        value = text.strip()
        if value in {str(g) for g in TARGETS}:
            return int(value)
        raise ValueError("Whole buns only. Choose 12, 24, 36 or 50 g")

    def __init__(self, sim):
        super().__init__(sim)
        self.tool = sim.view.create_articulation_view("/Tongs/handle")
        if self.tool.shared_metatype.fixed_base:
            raise RuntimeError("Tongs must be free to lift")
        self.buns = sim.view.create_rigid_body_view("/bun_*")
        self.order = np.argsort(self.buns.prim_paths)
        self.links = self.tool.shared_metatype.link_names
        self.joints = self.tool.shared_metatype.dof_names
        self.dock = self.pose()[:3].copy()
        slots = self.positions()
        self.tray = slots[:, :2]
        self.tray_z = slots[0, 2]
        self.count = 0
        self.holding = False
        names = {
            "left": "left_jaw",
            "right": "right_jaw",
            "press": "thumb_press",
            "handle": "handle",
        }
        obj = sim.stage.GetPrimAtPath("/World/Objects")
        self.tong_prims = [obj.GetChild(names[n]) for n in self.links]
        self.bun_prims = [obj.GetChild(p[1:]) for p in self.buns.prim_paths]
        tips = [BODY + "/" + n for n in sim.meta.link_names if n.startswith("right_")]
        self.forces = sim.view.create_rigid_contact_view(
            ["/Tongs/handle", "/Tongs/press"], [tips, tips]
        )
        self.thumb = ["thumb_" in p for p in tips]
        self.contacts = sim.view.create_rigid_contact_view(
            "/bun_*", ["/Tongs/left", "/Tongs/right", "/Balance/pan", "/Balance/base"]
        )
        self.tare = None

    def pose(self):
        return self.tool.get_root_transforms()[0].astype(float)

    def angles(self):
        q = self.tool.get_dof_positions()[0]
        return np.degrees([abs(q[self.joints.index(name)]) for name in ("left_pin", "right_pin")])

    def positions(self):
        return self.buns.get_transforms()[self.order, :3].astype(float)

    def load(self):
        forces = np.linalg.norm(self.forces.get_contact_force_matrix(STEP), axis=-1)
        return forces[0].sum(), forces[1, self.thumb].sum()

    def support(self):
        return np.linalg.norm(self.contacts.get_contact_force_matrix(STEP), axis=-1)[self.order]

    def show(self):
        super().show()
        for obj, pose in zip(self.tong_prims, self.tool.get_link_transforms()[0]):
            show_pose(obj, pose)
        for obj, pose in zip(self.bun_prims, self.buns.get_transforms()):
            show_pose(obj, pose)

    def grasp(self, sim):
        # Same diameter and four-finger wrap as the pipette. The thumb stays free.
        seed = sim.home.copy()
        seed[1] = [*ARM, *OPEN]
        # After parking, the tool may sit a few millimetres off centre.
        delta = self.pose()[:3] - self.dock
        side = sim.shift(seed, [ZERO, delta + [0.081, 0.013, 0.0485]])
        high = sim.shift(side, [ZERO, [0, 0, 0.135]])
        yield from sim.move(high, 102, "Reach")
        if self.tare is None:
            self.tare = float(self.balance.get_dof_positions()[0, self.pan])
        yield from sim.move(side, 55, "Approach")
        yield from sim.translate([ZERO, [-0.081, -0.013, 0]], 58, "Align")
        q = sim.target.copy()
        q[1, 7:] = np.array(CLOSED) * 0.955 + np.array(OPEN) * 0.045
        q[1, 7:12] = np.array(CLOSED[:5]) * 0.29 + np.array(OPEN[:5]) * 0.71
        self.open = q[1, 7:12].copy()
        yield from sim.move(q, 45, "Grip handle")
        yield from sim.move(q, 18, "Secure")
        yield from sim.translate([ZERO, [0, 0, 0.17]], 87, "Lift tongs")
        yield from sim.move(sim.target, 16, "Clear")
        if self.pose()[2] - self.dock[2] < 0.145 or self.load()[0] < 1:
            raise RuntimeError("Tongs not held clear of rack")
        yield from self.place(sim, [0.13, 0.505, 1.01], 65, "Clear rack")

    def press(self, sim, factor, label, ticks):
        # Only the five thumb joints move. The passive yoke and hinges have no commands.
        self.target = "thumb_press"
        q = sim.target.copy()
        q[1, 7:12] = self.open + factor * (np.array(CLOSED[:5]) - self.open)
        yield from sim.move(q, ticks, label)
        self.target = "handle"

    def center(self):
        poses = self.tool.get_link_transforms()[0]
        pts = []
        for sign, n in ((-1, "left"), (1, "right")):
            p = poses[self.links.index(n)]
            pts.append(p[:3] + Rotation.from_quat(p[3:]).apply([0.038 * sign, 0, -0.086]))
        return np.mean(pts, axis=0)

    def place(self, sim, goal, ticks, label, dock=False):
        # Correct the wrist around the *measured* midpoint, including drift in the hand.
        center = self.center()
        palm = sim.palms(sim.target)[1, :3, 3]
        r = Rotation.from_quat(self.pose()[3:])
        tilt = (
            r.inv()
            if dock
            else Rotation.align_vectors([[0.0, 0.0, 1.0]], [r.apply([0.0, 0.0, 1.0])])[0]
        )
        offset = goal - center + tilt.apply(palm - center) - (palm - center)
        q = sim.shift(sim.target, [ZERO, offset], [ZERO, tilt.as_rotvec()])
        yield from sim.move(q, ticks, label)
        yield from sim.move(sim.target, 10, label)

    def transfer(self, sim, i, adding):
        pos = self.positions()[i]
        top = pos + [0, 0, 0.119]
        source, destination = ("tray", "scale") if adding else ("scale", "tray")
        yield from self.place(sim, top, 59, f"Bun {i + 1} · Over {source}")
        yield from self.place(sim, pos + [0, 0, 0.043], 42, "Lower")
        yield from self.place(sim, pos + [0, 0, 0.021], 24, "Line up")
        if self.angles().max() > 3:
            raise RuntimeError("Tongs did not open")
        yield from self.press(sim, 0.68, "Squeeze", 38)
        yield from sim.move(sim.target, 15, "Pinch")
        if self.load()[1] < 0.3 or self.angles().min() < 4:
            raise RuntimeError("Thumb did not close both jaws")
        yield from self.place(sim, top, 48, "Raise")
        x, y = self.tray[i]
        if adding:
            x = self.parts["pan"][2][0]
        # Each bun must travel unsupported, with pressure from both jaws.
        held = 0
        for label in self.place(sim, [x, y, top[2]], 60, "Transfer"):
            contact = self.support()[i]
            if (
                self.positions()[i, 2] - pos[2] > 0.055
                and contact[:2].min() > 0.025
                and contact[2:].max() < 0.01
            ):
                held += 1
            yield label
        if held < 40 or self.positions()[i, 2] - pos[2] < 0.055 or self.load()[0] < 1:
            raise RuntimeError("Bun lost in transit")
        z = self.tray_z
        if adding:
            z = self.parts["pan"][2][2] + float(self.balance.get_dof_positions()[0, self.pan])
        yield from self.place(
            sim, [x, y, z + 0.022], 42 if adding else 52, f"Lower onto {destination}"
        )
        yield from self.press(sim, -0.1, "Release", 35)
        yield from sim.move(sim.target, 10, "Open")
        yield from self.place(sim, [x, y, top[2]], 42, f"Clear {destination}")
        if self.angles().max() > 3:
            raise RuntimeError("Spring return incomplete")

    def park(self, sim):
        yield from self.place(sim, [0.13, 0.51, 1.022], 65, "Return")
        yield from self.place(sim, [0.30, 0.51, 1.018], 65, "Above rack", True)
        yield from self.place(sim, [0.30, 0.51, 0.998], 25, "Align rack", True)
        yield from sim.translate([ZERO, [0.0, 0.0, -0.144]], 97, "Dock")
        yield from sim.move(sim.target, 16, "Seat")
        q = sim.target.copy()
        q[1, 7:] = OPEN
        yield from sim.move(q, 58, "Let go")
        yield from sim.translate([ZERO, [0.10, 0.014, 0]], 53, "Withdraw")
        yield from sim.translate([ZERO, [0.0, 0.0, 0.1]], 50, "Back")
        yield from sim.move(sim.home, 96, "Home")

    def check(self, count, reading):
        support = self.support()
        if not np.isfinite(support).all() or not np.isfinite(reading):
            raise RuntimeError("Invalid scale or contact reading")
        expected = np.arange(len(TARGETS)) < count
        on_scale = support[:, 2] > 0.05
        if not np.array_equal(on_scale, expected) or np.any(support[:, :2] > 0.01):
            raise RuntimeError("Check the buns on the scale")
        # The tray and scale housing share a fixed base. Check the tray slots as well.
        drift = np.linalg.norm(self.positions()[:, :2] - self.tray, axis=1)
        if (
            np.any(support[~expected, 3] < 0.05)
            or np.any(drift[~expected] > 0.03)
            or np.any(support[expected, 3] > 0.01)
        ):
            raise RuntimeError("A bun is off its plate")
        if abs(reading - LOADS[count]) > TOLERANCE:
            raise RuntimeError("Unexpected weight")

    def readout(self, motion):
        for label in motion:
            if self.tare is None:
                yield "Taring empty scale"
            else:
                self.sample()
                yield f"{self.indicated:.1f} / {self.grams} g  ·  {label}"

    def run(self, sim, index):
        if index == 0:
            goal = TARGETS.index(self.grams) + 1
        elif index in (1, 2):
            goal = self.count + (1 if index == 1 else -1)
            if not 0 <= goal <= self.capacity:
                raise ValueError("Scale is full" if index == 1 else "Scale is empty")
            self.grams = LOADS[goal]
        else:
            raise ValueError("Unknown weighing action")
        self.target = "handle"
        if not self.holding:
            sim.set_hand_friction(1.0, 0.9)
            yield from self.readout(self.grasp(sim))
            self.holding = True
        while self.count != goal:
            adding = self.count < goal
            i = self.count if adding else self.count - 1
            yield from self.readout(self.transfer(sim, i, adding))
            reading = yield from self.settle(sim, 15)
            count = self.count + (1 if adding else -1)
            self.check(count, reading)
            self.count = count
        # Between single steps the simulator pauses with the jaws clear.
        if index == 0 or not self.count:
            yield from self.readout(self.park(sim))
            self.holding = False
        self.target = "pan"
        self.result = yield from self.settle(sim, 30)
        self.check(self.count, self.result)
        if self.holding:
            if self.load()[0] < 1 or self.angles().max() > 3:
                raise RuntimeError("Tongs not held open")
        elif (
            np.linalg.norm(self.pose()[:3] - self.dock) > 0.012
            or self.load()[0] > 0.1
            or self.angles().max() > 3
        ):
            raise RuntimeError("Tongs not seated on rack")
        if abs(self.result - self.grams) > TOLERANCE:
            raise RuntimeError("Final mass off target")
