"""Bilateral side grip and transfer of the free carton."""

import numpy as np
from pxr import Gf, Usd
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

# Nominal configurations with all five fingertips tangent to each side wall.
# The palms move inward from here to load the compliant pads.
# fmt: off
TOUCH = np.array([
    [
        0.51536, -0.49239, -0.20687, -1.93361, -2.29836, 0.635, 0.955,
        0.9801, 1.4097, 0.95039, -0.06493, -0.142,
        0.02712, 0.59055, 0.79476, 0.27493,
        -0.20887, 0.64429, 0.97991, 0.2503,
        -0.4183, 0.6798, 0.8197, 0.27547,
        -0.5056, 0.77084, 0.40055, 0.24338,
    ],
    [
        0.51766, -0.49261, -0.20976, -1.93414, -2.29794, 0.635, 0.955,
        0.98151, 1.4097, 0.9497, -0.06619, -0.142,
        0.02749, 0.59479, 0.7899, 0.27159,
        -0.20877, 0.64674, 0.97584, 0.2525,
        -0.4183, 0.68039, 0.81824, 0.27656,
        -0.5056, 0.76933, 0.40202, 0.24286,
    ],
])
# fmt: on


ORIGIN = np.array([-0.0014625, 0.4194])


class Carton:
    actions = ("Refresh Target", "Move Carton")
    target = "carton"

    def __init__(self, sim):
        mat = sim.stage.GetPrimAtPath("/World/CartonGoal")
        self.mat = mat.GetAttribute("xformOp:translate")
        self.heading = mat.GetAttribute("xformOp:rotateZ")
        self.palms = sim.palms(TOUCH)[:, :3, 3]
        self.local = self.palms - [*ORIGIN, 0]
        self.local[:, 1] += 0.012
        self.box = sim.view.create_rigid_body_view("/carton")
        self.model = sim.stage.GetPrimAtPath("/World/Objects/carton")
        fingers = ("thumb", "index", "middle", "ring", "little")
        tips = [f"{BODY}/{side}_{finger}_DIP_Link" for side in ("left", "right") for finger in fingers]
        self.contacts = sim.view.create_rigid_contact_view(tips, [["/carton"]] * len(tips))
        # Match the carton's surface friction, preserving compliant material entries.
        materials = sim.hand.get_material_properties()
        materials[..., :2] = (1.2, 1.0)
        sim.hand.set_material_properties(materials, np.array([0], np.int32))

    def pose(self):
        return self.box.get_transforms()[0]

    def show(self):
        show_pose(self.model, self.pose())

    def forces(self):
        matrix = self.contacts.get_contact_force_matrix(STEP)
        return np.linalg.norm(matrix, axis=-1).reshape(2, -1).sum(axis=1)

    def state(self):
        pose = self.pose()
        x, y = pose[:2]
        heading = Rotation.from_quat(pose[3:]).as_euler("xyz")[2]
        return np.array([x, y, heading])

    def goal(self):
        return np.array([*self.mat.Get()[:2], np.radians(self.heading.Get())])

    def hands(self, sim, pose, height=0.0, gap=-0.014, seed=TOUCH, angle=0.0):
        x, y, yaw = pose
        local = self.local.copy()
        local[:, 0] += [-gap, gap]
        target = Rotation.from_euler("z", yaw).apply(local) + [x, y, height]
        current = self.palms if seed is TOUCH else sim.palms(seed)[:, :3, 3]
        return sim.shift(seed, target - current, [0, 0, yaw - angle])

    def approach(self, sim, pose):
        opened = self.hands(sim, pose, gap=0.052)
        via = 0.55 * sim.home + 0.45 * opened
        via[:, 1] += 0.64
        # Check the palm envelope against the oriented carton and the table.
        inverse = Rotation.from_euler("z", -pose[2])
        for q in (*np.linspace(opened, via, 9), *np.linspace(via, sim.home, 9)):
            palms = sim.palms(q)[:, :3, 3]
            local = inverse.apply(palms - [*pose[:2], 0])
            clearance = np.abs(local) - [0.151, 0.177, 1.039]
            if clearance.max(axis=1).min() < 0.09 or palms[:, 2].min() < 1.026:
                raise RuntimeError("Hand clearance")
        return via, opened

    @staticmethod
    def arc(start, goal, t):
        # Minimum-jerk progress along a shared lifting arc, in the box frame.
        s = t**3 * (10 + t * (6 * t - 15))
        progress = s**3 * (10 + s * (6 * s - 15))
        return start + (goal - start) * progress, 0.54 * s * (1 - s)

    def reachable(self, sim, start, goal):
        self.approach(sim, goal)
        # Leave room to regrasp after small placement errors in either direction.
        for direction in (-1, 1):
            margin = goal + [direction * 0.009, 0.012, direction * 0.035]
            self.hands(sim, margin, gap=0.052)
            self.hands(sim, margin, 0.10)
        for t in np.linspace(0, 1, 9):
            pose, height = self.arc(start, goal, t)
            self.hands(sim, pose, height)

    def refresh(self, sim):
        start = self.state()
        previous = self.goal()
        # The full 36 x 40 cm mat, including its rotated corners, stays on the table.
        for goal in np.random.default_rng().uniform(
            [-0.155, 0.376, -0.21], [0.155, 0.54, 0.21], size=(64, 3)
        ):
            if (
                np.linalg.norm(goal[:2] - start[:2]) < 0.075
                or np.linalg.norm(goal[:2] - previous[:2]) < 0.065
            ):
                continue
            try:
                self.reachable(sim, start, goal)
            except RuntimeError:
                continue
            with Usd.EditContext(sim.stage, sim.edits):
                self.mat.Set(Gf.Vec3d(*goal[:2], 0.8225))
                self.heading.Set(float(np.degrees(goal[2])))
            return
        raise RuntimeError("No clear route")

    def run(self, sim, index):
        start, goal = self.state(), self.goal()
        via, opened = self.approach(sim, start)
        out, release = self.approach(sim, goal)
        yield from sim.move(via, 96, "Approaching")
        yield from sim.move(opened, 96, "Lowering hands")
        yield from sim.move(self.hands(sim, start), 84, "Gripping")
        support = 0
        correction = np.zeros(3)
        angle = start[2]
        for t in np.arange(1, 301) / 300:
            nominal, height = self.arc(start, goal, t)
            # Common corrections keep the grip width constant through the turn.
            if 0.12 < t < 0.96 and self.pose()[2] > 0.8405:
                error = nominal - self.state()
                correction += np.clip(2.8 * error, [-0.06, -0.06, -0.2], [0.06, 0.06, 0.2]) / 60
                correction = np.clip(correction, [-0.085, -0.085, -0.23], [0.085, 0.085, 0.23])
            pose = nominal + correction
            q = self.hands(sim, pose, height, seed=sim.target, angle=angle)
            angle = pose[2]
            yield sim.step(q, "Lifting" if t < 0.35 else "Carrying" if t < 0.73 else "Placing")
            if self.pose()[2] > 0.9025 and self.forces().min() > 0.3:
                support += 1
        if support < 30:
            raise RuntimeError("Carton slipped")
        yield from sim.move(release, 64, "Releasing")
        yield from sim.move(out, 96, "Withdrawing")
        yield from sim.move(sim.home, 96, "Returning home")

        rest = self.pose().copy()
        inverse = Rotation.from_euler("z", -goal[2])
        rotation = inverse * Rotation.from_quat(rest[3:])
        footprint = np.abs(rotation.as_matrix()[:2, :2]) @ [0.15064, 0.1764]
        error = np.abs(inverse.apply(rest[:3] - [*goal[:2], 0.8225])[:2])
        if (
            np.linalg.norm(error) >= 0.025
            or np.any(error + footprint > [0.18, 0.20])
            or rotation.magnitude() >= 0.05
            or abs(rest[2] - 0.8225) > 0.01
        ):
            raise RuntimeError("Carton off target")
        for _ in range(120):
            yield sim.step(sim.home, "Checking placement")
            pose = self.pose()
            if (
                np.linalg.norm(pose[:3] - rest[:3]) >= 0.003
                or abs(pose[3:] @ rest[3:]) < np.cos(0.02)
                or self.forces().max() >= 0.05
            ):
                raise RuntimeError("Carton not settled")
