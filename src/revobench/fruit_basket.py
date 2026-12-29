"""Alternate hands, overlapping each pickup with the previous delivery."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from . import stack
from .physics import BODY, STEP, show_pose

FRUIT = ("apple", "lemon", "lime", "tangerine", "pear")
SLOTS = ((0.087, -0.05), (-0.088, -0.05), (0.083, 0.05), (-0.086, 0.05), (-0.012, 0))
GRIPS = (0.77, 0.66, 0.74, 0.71, 0.85)
OFFSETS = ((0, 0, -0.002), (0, 0, 0.001), (0, 0, 0.001), (0, 0, 0.004), (-0.029, -0.001, 0.002))
BEAT = 99  # Ticks between alternating reaches at 60 Hz.
RETURN = 257


def fingers(amount, *, tuck=False):
    # Use the stack wrist pose, spreading the index and middle across the fruit.
    pinch = np.array(stack.OPEN) + amount * (np.array(stack.GRIP) - stack.OPEN)
    pinch[0] = 1.56
    # Only low fruit and bottle picks need extra clearance under the idle fingers.
    curled = stack.CURL[4:]
    if tuck:
        curled = [-0.20, 1.45, 1.24, 1.1, -0.24, 1.45, 1.24, 1.1]
    return np.r_[pinch, -0.15, pinch[6] + 0.083, pinch[7] + 0.076, pinch[8], curled]


def contained(points):
    """Check the full hull against the taper and rim in basket coordinates."""
    z = points[:, 2]
    return (
        z.min() > 0.005
        and z.max() < 0.116
        and np.all(np.abs(points[:, :2]) < [0.156, 0.118] + z[:, None] * [0.162, 0.137])
    )


def delivery(sim, index, start, basket, previous):
    side = (index + 1) % 2
    sign = 2 * side - 1
    seed = sim.home.copy()
    seed[side, :7] = stack.ARM
    offset = np.array([0.162 * sign, 0.565, 0.868])
    pick = start + OFFSETS[index]
    drop = basket + [*SLOTS[index], 0.183 if index == 4 else 0.166]
    # Reuse the grasp height above the table at the basket floor. The pear
    # needs more clearance as it settles into the space between the citrus.
    clearance = 0.041 if index == 4 else 0.018
    landing = basket + [*SLOTS[index], pick[2] - 0.8225 + clearance]
    grip = GRIPS[index]

    def pose(p, amount=0):
        delta = np.zeros((2, 3))
        delta[side] = p - offset
        arm = sim.shift(seed, delta)[side, :7]
        return np.r_[arm, fingers(amount, tuck=True)]

    waypoints = {
        0: previous,
        26: pose(pick + [0, 0, 0.112]),
        40: pose(pick + [0, 0, 0.029]),
        48: pose(pick + [0, 0, 0.012], 0.1 * grip),
        56: pose(pick + [0, 0, 0.003], 0.46 * grip),
        65: pose(pick, grip),
        69: pose(pick, grip),
        86: pose(pick + [0, 0, 0.116], grip),
        100: pose([0.248 * sign, pick[1] * 0.66 + drop[1] * 0.34, 1.023], grip),
        113: pose(drop + [0, 0, 0.009], grip),
        119: pose(drop, grip),
        149: pose(landing + [0, 0, 0.012], grip),
        161: pose(landing, grip),
        174: pose(landing),
        2 * BEAT - 1: pose(drop + [0.006 * sign, 0, 0.009]),
    }
    # On repeat reaches, clear the near wall before lowering the wrist.
    if index >= 2:
        waypoints[14] = pose([0.228 * sign, pick[1] * 0.63 + 0.185, 1.025])
    if index >= len(FRUIT) - 2:
        waypoints[218] = pose([0.235 * sign, 0.494, 1.062])
        waypoints[RETURN] = sim.home[side]
    # Keep monotone joint segments but join successive deliveries at rest.
    times, nodes = zip(*sorted(waypoints.items()))
    slopes = PchipInterpolator(times, nodes).derivative()(times)
    slopes[[0, -1]] = 0
    return CubicHermiteSpline(times, nodes, slopes)(np.arange(times[-1] + 1))


class FruitBasket:
    actions = ("Fill Basket",)
    target = FRUIT[0]

    def __init__(self, sim):
        sim.set_hand_friction(0.95, 0.85)
        paths = ["/" + n for n in (*FRUIT, "basket")]
        self.items = [sim.view.create_rigid_body_view(p) for p in paths]
        self.models = [sim.stage.GetPrimAtPath("/World/Objects" + p) for p in paths]
        tips = [
            f"{BODY}/{side}_{finger}_DIP_Link"
            for side in ("left", "right")
            for finger in ("thumb", "index", "middle", "ring", "little")
        ]
        self.contacts = sim.view.create_rigid_contact_view(paths[:-1], [tips] * len(FRUIT))
        self.carried = np.zeros(len(FRUIT), dtype=bool)
        self.hulls = [
            np.asarray(model.GetChild("skin").GetAttribute("points").Get())
            for model in self.models[:-1]
        ]

    def show(self):
        for model, body in zip(self.models, self.items):
            show_pose(model, body.get_transforms()[0])

    def poses(self):
        return np.array([obj.get_transforms()[0] for obj in self.items])

    def forces(self):
        return np.linalg.norm(self.contacts.get_contact_force_matrix(STEP), axis=-1).reshape(
            len(FRUIT), 2, 5
        )

    def stable(self):
        poses = self.poses()
        speeds = np.array([body.get_velocities()[0] for body in self.items])
        basket = poses[-1]
        frame = Rotation.from_quat(basket[3:]).inv()
        if (
            not self.carried.all()
            or frame.as_matrix()[2, 2] < 0.99
            or abs(basket[2] - 0.8235) > 0.004
            or self.forces().max() > 0.05
            or np.linalg.norm(speeds[:, :3], axis=1).max() > 0.02
            or np.linalg.norm(speeds[:, 3:], axis=1).max() > 0.25
        ):
            return False
        for p, hull in zip(poses, self.hulls):
            world = Rotation.from_quat(p[3:]).apply(hull) + p[:3]
            if not contained(frame.apply(world - basket[:3])):
                return False
        return True

    def run(self, sim, index):
        yield from sim.move(sim.home, 18, "Settling")
        initial = self.poses()
        plans = {}
        for t in range((len(FRUIT) - 1) * BEAT + RETURN + 1):
            if t % BEAT == 0 and t // BEAT < len(FRUIT):
                i = t // BEAT
                side = (i + 1) % 2
                p = self.poses()
                plans[side] = (i, t, delivery(sim, i, p[i, :3], p[-1, :3], sim.target[side]))
            q = sim.home.copy()
            for side, (_, start, plan) in plans.items():
                q[side] = plan[min(t - start, len(plan) - 1)]
            # Track the held fruit until the next grasp closes.
            current = min(len(FRUIT) - 1, max(0, (t - 59) // BEAT))
            self.target = FRUIT[current]
            yield sim.step(q, f"{current + 1}/{len(FRUIT)} · {self.target.title()}")
            poses = self.poses()
            forces = self.forces()
            for side, (i, _, _) in plans.items():
                f = forces[i, side]
                offset = poses[i, :3] - poses[-1, :3]
                self.carried[i] |= (
                    poses[i, 2] - initial[i, 2] > 0.10
                    and offset[2] > 0.144
                    and abs(offset[0]) < 0.128
                    and abs(offset[1]) < 0.090
                    and f[0] > 0.1
                    and f[1:3].max() > 0.1
                )
        yield from sim.move(sim.home, 68, "Checking basket")
        if not self.stable():
            raise RuntimeError("All five fruit must be carried over the rim, released and settled")
