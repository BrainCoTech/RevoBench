"""Carry the micropipette between both vessels and cycle its spring plunger at each."""

import numpy as np
from pxr import Gf
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

ZERO = [0, 0, 0]
ARM = [1.6105472, -1.3095041, -1.6805504, -1.6987127, -0.2643453, 0.1103238, -0.2146903]
OPEN = (
    [0.0216596, 0.8204107, 0.3502004, 0.0392728, 1.7190714]
    + [0.2, 0.65, 0.65, 0.65] * 3
    + [0.1744, 0.65, 0.65, 0.65]
)
CLOSED = [
    0.00001,
    0.5677665,
    0.2616099,
    1.5532899,
    1.1706962,
    # Wrap each finger at a different height on the barrel.
    -0.058, 1.27, 0.97, 1.59,
    -0.015, 1.395, 0.83, 1.59,
    0.006, 1.37, 0.775, 1.59,
    0.027, 1.155, 1.05, 1.59,
]


class Pipette:
    robot = "sop_lab_revotron"
    actions = ("Pick Up", "Press", "Dock")
    targets = ("micropipette",) * 3

    def __init__(self, sim):
        from .lab_motion import LabMotion

        self.motion = LabMotion(sim)
        self.button = sim.view.create_rigid_body_view("/micropipette/plunger_button")
        self.pressure = sim.view.create_rigid_contact_view(
            "/micropipette/plunger_button", [BODY + "/right_thumb_DIP_Link"]
        )
        names = [
            "micropipette",
            "pipette_stand",
            "tube_rack",
            "tube_cap",
            "sample_tube",
            "reagent_vial",
        ]
        self.objs = [sim.stage.GetPrimAtPath("/World/Objects/" + n) for n in names]
        self.slider = (
            self.objs[0]
            .GetChild("Model")
            .GetChild("plunger_button")
            .GetAttribute("xformOp:translate")
        )
        paths = [
            "/" + n + ("/body" if n in ("micropipette", "sample_tube") else "") for n in names
        ]
        self.rigid = [sim.view.create_rigid_body_view(path) for path in paths]
        fingers = [
            f"{BODY}/right_{f}_{j}_Link"
            for f in ["thumb", "index", "middle", "ring", "little"]
            for j in ["MCP", "PIP", "DIP"]
        ]
        self.contacts = sim.view.create_rigid_contact_view(
            "/micropipette/body", fingers + ["/pipette_stand"]
        )

        vessels = paths[2:]
        moving = ["/micropipette/body", "/micropipette/plunger_button"]
        moving.extend(f"{BODY}/{link}" for link in sim.meta.link_names)
        self.obstacles = sim.view.create_rigid_contact_view(vessels, [moving] * len(vessels))
        self.initial = [self.pose(i) for i in range(2, len(paths))]

    def before_step(self):
        if self.obstacles.get_contact_force_matrix(STEP).any():
            raise RuntimeError("Contact with labware")
        # The cap and tube settle vertically by up to 0.8 mm under gravity.
        for i, start in enumerate(self.initial, 2):
            p = self.pose(i)
            if (
                np.linalg.norm(p[:2] - start[:2]) > 0.0005
                or abs(p[2] - start[2]) > 0.001
                or abs(np.dot(p[3:], start[3:])) < 0.99999
            ):
                raise RuntimeError("Labware moved")
        self.motion.before_step()

    def grip(self):
        return np.linalg.norm(self.contacts.get_contact_force_matrix(STEP)[0, :-1])

    def pose(self, i=0):
        return self.rigid[i].get_transforms()[0].astype(float)

    def show(self):
        for i, obj in enumerate(self.objs):
            show_pose(obj, self.pose(i))
        self.slider.Set(Gf.Vec3d(0, 0, 0.138 - self.travel()))

    def travel(self):
        p = self.pose()
        return (
            0.138
            - Rotation.from_quat(p[3:]).inv().apply(self.button.get_transforms()[0, :3] - p[:3])[2]
        )

    def run(self, sim, index):
        if index == 1:
            # Turn the wrist into the cross-body reach while the tip is clear.
            # Dry cycle inside the open neck, 13 mm above the buffer.
            vial = self.pose(5)[:3] + [0, 0, 0.093]
            yield from self.station(sim, vial, 0.32, 152, "Aspirate")
            # Keep the tube capped. Aim at the tube axis, 6 mm above the cap.
            tube = np.array([*self.pose(4)[:2], self.pose(3)[2] + 0.0289 + 0.006])
            yield from self.station(sim, tube, -0.32, 103, "Dispense")
            return
        seed = sim.home.copy()
        seed[1] = [*ARM, *OPEN]
        # Leave clearance to the palm and the little MCP during the reach.
        offset = sim.palms(seed)[1, :3, :3] @ [-0.0011, 0, 0.0017]
        seed = sim.shift(seed, [ZERO, offset])
        high = sim.shift(seed, [ZERO, [0.081, 0.013, 0.15]])
        side = sim.shift(seed, [ZERO, [0.081, 0.013, 0]])
        if index == 0:
            yield from sim.move(high, 138, "Approach")
            yield from sim.move(side, 81, "Lower")
            yield from sim.translate([ZERO, [-0.081, -0.013, 0]], 63, "Reach")
            q = sim.target.copy()
            q[1, 12:] = (
                -0.058, 1.259, 0.989, 1.59,
                -0.015, 1.401, 0.866, 1.59,
                0.006, 1.373, 0.878, 1.59,
                0.027, 1.147, 1.058, 1.575,
            )
            # Wrap four fingers while leaving the thumb just above the button.
            q[1, 7:12] = np.array(CLOSED[:5]) * 0.29 + np.array(OPEN[:5]) * 0.71
            yield from sim.move(q, 45, "Grip")
            yield from sim.move(q, 21, "Hold")
            yield from sim.translate([ZERO, [0, 0, 0.15]], 87, "Lift")
            yield from sim.move(sim.target, 24, "Steady")
            if self.pose()[2] - self.pose(1)[2] < 0.21 or self.grip() < 1 or self.travel() > 0.003:
                raise RuntimeError("Tool not held clear of stand")
            return

        yield from self.carry(sim, [*self.pose(1)[:2], 1.012], 116, "Return to stand")
        # Correct tilt around the measured tool center, not the wrist.
        for h, duration in [(0.116, 46), (0.052, 62), (0.013, 45), (0.002, 36)]:
            p = self.pose()
            axis = Rotation.from_quat(p[3:]).apply([0, 0, 1])
            delta = Rotation.align_vectors([0, 0, 1], axis)[0]
            c = sim.palms(sim.target)[1, :3, 3]
            goal = self.pose(1)[:3] + [0, 0, 0.102 + h]
            q = sim.shift(
                sim.target, [ZERO, goal + delta.apply(c - p[:3]) - c], [ZERO, delta.as_rotvec()]
            )
            yield from sim.move(q, duration, "Lower into stand")
        q = sim.target.copy()
        q[1, 7:] = OPEN
        yield from sim.move(q, 60, "Release")
        yield from sim.move(side, 63, "Withdraw")
        yield from sim.move(high, 85, "Raise")
        yield from sim.move(sim.home, 132, "Home")
        # Require several quiet samples on the seat after the hand has left.
        quiet = 0
        for label in sim.move(sim.home, 90, "Checking stand"):
            yield label
            speed = np.linalg.norm(self.rigid[0].get_velocities())
            quiet = quiet + 1 if speed <= 0.005 else 0
            if quiet == 4:
                break
        self.before_step()
        p = self.pose()
        offset = p[:3] - self.pose(1)[:3]
        upright = Rotation.from_quat(p[3:]).as_matrix()[2, 2]
        if (
            np.linalg.norm(offset[:2]) > 0.004
            or abs(offset[2] - 0.102) > 0.001
            or upright < 0.999
            or quiet < 4
            or self.grip() > 0.1
        ):
            raise RuntimeError("Tool not seated in stand")
        self.result = self.motion.verify()

    def tip(self):
        pose = self.pose()
        return pose[:3] + Rotation.from_quat(pose[3:]).apply([0, 0, -0.088])

    def carry(self, sim, goal, ticks, label, yaw=0.0):
        # Rotate about the measured tip so wrist tilt cannot sweep it into a rim.
        axis = Rotation.from_quat(self.pose()[3:]).apply([0, 0, 1])
        upright = Rotation.align_vectors([0, 0, 1], axis)[0]
        turn = (Rotation.from_rotvec([0, 0, yaw]) * upright).as_rotvec()
        tip = self.tip()
        arm = sim.palms(sim.target)[1, :3, 3] - tip
        previous = 0
        for t in np.arange(1, ticks + 1) / ticks:
            u = t**3 * (10 + t * (6 * t - 15))
            rot = Rotation.from_rotvec(turn * u)
            palm = tip + (goal - tip) * u + rot.apply(arm)
            delta = palm - sim.palms(sim.target)[1, :3, 3]
            q = sim.shift(sim.target, [ZERO, delta], [ZERO, turn * (u - previous)])
            yield sim.step(q, label)
            previous = u
            if self.grip() < 1 or self.travel() > 0.003:
                raise RuntimeError("Unstable pipette grip")

    def station(self, sim, mouth, yaw, ticks, label):
        high = [*mouth[:2], 1.012]
        yield from self.carry(sim, high, ticks, "Move to " + label.lower(), yaw)
        yield from self.carry(sim, mouth, 60, "Lower tip")
        for status in self.press(sim, label):
            if np.linalg.norm(self.tip() - mouth) > 0.006 or self.grip() < 1:
                raise RuntimeError("Pipette moved off station")
            yield status
        yield from self.carry(sim, high, 60, "Lift clear")

    def press(self, sim, action):
        # Follow the thumb on the plunger and the four pads during transport.
        self.targets = ("micropipette", "plunger", "micropipette")
        base = sim.target.copy()
        q = base.copy()
        q[1, 7:12] = CLOSED[:5]
        pressed = False
        for label in sim.move(q, 55, action):
            yield label
            if (
                self.travel() > 0.009
                and np.linalg.norm(self.pressure.get_contact_force_matrix(STEP)) > 0.2
            ):
                pressed = True
                break
        yield from sim.move(sim.target, 12, "Hold")
        yield from sim.move(base, 38, "Release button")
        yield from sim.move(base, 16, "Spring return")
        self.targets = type(self).targets
        if (
            not pressed
            or self.travel() > 0.003
            or self.pressure.get_contact_force_matrix(STEP).any()
        ):
            raise RuntimeError("Button cycle incomplete")
