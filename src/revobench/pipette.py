"""Grip an empty tool, press its spring-loaded button and return it to its stand."""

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
    -0.1294191,
    1.2800741,
    1.0167651,
    1.59779,
    -0.0923448,
    1.4963206,
    0.8322264,
    1.59779,
    0.0661528,
    1.4075801,
    0.9061988,
    1.59779,
    0.17449,
    1.1251752,
    1.1031159,
    1.597788,
]


class Pipette:
    actions = ("Pick Up", "Press", "Dock")
    targets = ("micropipette", "plunger", "micropipette")

    def __init__(self, sim):
        sim.set_hand_friction(1.0, 0.9)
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
        self.rigid = [
            sim.view.create_rigid_body_view(
                "/" + n + ("/body" if n in ("micropipette", "sample_tube") else "")
            )
            for n in names
        ]
        fingers = [
            f"{BODY}/right_{f}_{j}_Link"
            for f in ["thumb", "index", "middle", "ring", "little"]
            for j in ["MCP", "PIP", "DIP"]
        ]
        self.contacts = sim.view.create_rigid_contact_view(
            "/micropipette/body", fingers + ["/pipette_stand"]
        )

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
            yield from self.press(sim)
            return
        seed = sim.home.copy()
        seed[1] = [*ARM, *OPEN]
        high = sim.shift(seed, [ZERO, [0.081, 0.013, 0.15]])
        side = sim.shift(seed, [ZERO, [0.081, 0.013, 0]])
        if index == 0:
            yield from sim.move(high, 138, "Approach")
            yield from sim.move(side, 81, "Lower")
            yield from sim.translate([ZERO, [-0.081, -0.013, 0]], 63, "Reach")
            q = sim.target.copy()
            q[1, 7:] = CLOSED
            # Wrap four fingers while leaving the thumb just above the button.
            q[1, 7:12] = np.array(CLOSED[:5]) * 0.29 + np.array(OPEN[:5]) * 0.71
            yield from sim.move(q, 45, "Grip")
            yield from sim.move(q, 21, "Hold")
            yield from sim.translate([ZERO, [0, 0, 0.15]], 87, "Lift")
            yield from sim.move(sim.target, 24, "Steady")
            if self.pose()[2] - self.pose(1)[2] < 0.21 or self.grip() < 1 or self.travel() > 0.003:
                raise RuntimeError("Tool not held clear of stand")
            return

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
        p = self.pose()
        offset = p[:3] - self.pose(1)[:3]
        upright = Rotation.from_quat(p[3:]).as_matrix()[2, 2]
        if (
            np.linalg.norm(offset[:2]) > 0.012
            or abs(offset[2] - 0.102) > 0.005
            or upright < 0.985
            or self.grip() > 0.1
        ):
            raise RuntimeError("Tool not seated in stand")

    def press(self, sim):
        base = sim.target.copy()
        q = base.copy()
        q[1, 7:12] = CLOSED[:5]
        pressed = False
        for label in sim.move(q, 55, "Push button"):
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
        if not pressed or self.travel() > 0.003 or self.grip() < 1:
            raise RuntimeError("Button cycle incomplete")
