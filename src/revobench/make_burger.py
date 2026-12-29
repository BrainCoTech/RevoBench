"""Pick from alternating side plates and build a burger on the serving dish."""

import numpy as np
from scipy.spatial.transform import Rotation

from .fruit_basket import fingers
from .motion import joint_spline
from .physics import BODY, STEP, show_pose
from .stack import ARM

# Thickness, finger closure, pinch offset and placement clearance in stacking order.
HEIGHT = np.array([0.022, 0.021, 0.012, 0.015, 0.015, 0.030])
GRIP = (0.59, 0.59, 0.61, 0.65, 0.55, 0.58)
OFFSET = (0.002, 0.002, 0.003, 0.003, 0.003, 0)
CLEARANCE = (0.0015, 0.004, 0.002, 0.004, 0.022, 0.0015)
CENTERS = 0.8325 + HEIGHT.cumsum() - HEIGHT / 2
PLATE = np.array([0, 0.505])


def tripod_grip(layer, closure):
    q = fingers(closure)
    if layer in ("cheese", "tomato", "lettuce"):
        # Bring both opposing pads down to the same narrow band on thin slices.
        curl = [0.29, -0.23, -0.49] if layer == "lettuce" else [0.23, -0.23, -0.28]
        q[6:9] += closure * np.array(curl)
        q[10:13] += [-0.045, 0.052, 0.10]
    # Keep the spare fingers flexed clear of both the rim and one another.
    q[-8:] = (0.03, 1.48, 1.08, 0.92, -0.03, 1.06, 0.96, 0.86)
    return q


class Burger:
    robot = "tabletop_revotron"
    actions = ("Base", "Patty", "Cheese", "Tomato", "Lettuce", "Top")
    targets = ("bottom_bun", "patty", "cheese", "tomato", "lettuce", "top_bun")
    target = targets[0]

    def __init__(self, sim):
        self.free_arm = iter(())
        self.sim = sim
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.array([0], np.int32)
        self.previous = sim.home
        self.part = 0
        paths = ["/" + name for name in self.targets]
        self.food = [sim.view.create_rigid_body_view(p) for p in paths]
        self.models = [sim.stage.GetPrimAtPath("/World/Objects" + p) for p in paths]
        tips = [
            f"{BODY}/{side}_{finger}_DIP_Link"
            for side in ("left", "right")
            for finger in ("thumb", "index", "middle", "ring", "little")
        ]
        self.contacts = sim.view.create_rigid_contact_view(paths, [tips] * len(paths))
        # Every ingredient needs direct support from the preceding layer.
        self.support = sim.view.create_rigid_contact_view(
            paths, [[p] for p in ("/serve/base", *paths[:-1])]
        )

    def before_step(self):
        # Ramp only the joint targets across the eight PhysX substeps.
        self.part += 1
        q = self.previous + (self.sim.target - self.previous) * (self.part / 8)
        self.drive[0, self.sim.ids] = q
        self.sim.hand.set_dof_position_targets(self.drive, self.instances)
        if self.part == 8:
            self.previous = self.sim.target
            self.part = 0

    def show(self):
        for model, body in zip(self.models, self.food):
            show_pose(model, body.get_transforms()[0])

    def forces(self):
        return np.linalg.norm(self.contacts.get_contact_force_matrix(STEP), axis=2).reshape(
            -1, 2, 5
        )

    def stack(self, count):
        return np.array([body.get_transforms()[0] for body in self.food[:count]])

    def check(self, previous):
        count = len(previous)
        poses = self.stack(count)
        loads = self.support.get_contact_force_matrix(STEP)[:count, 0, 2]
        if (
            np.linalg.norm(poses[:, :2] - PLATE, axis=1).max() > 0.012
            or abs(poses[:, 2] - CENTERS[:count]).max() > 0.003
            or Rotation.from_quat(poses[:, 3:]).as_matrix()[:, 2, 2].min() < 0.995
            or abs(poses[:, :3] - previous[:, :3]).max() > 0.001
            or abs(loads).min() < 0.05
            or self.forces().max() > 0.05
        ):
            raise RuntimeError("Check that each layer is released and supported on the plate")

    def run(self, sim, index):
        side = (index + 1) % 2
        other = 1 - side

        def center(i):
            return self.food[i].get_transforms()[0, :3].astype(float)

        def pinch(i, point, closure=0):
            arm = (i + 1) % 2
            seed = sim.home.copy()
            seed[arm, :7] = ARM
            delta = np.zeros((2, 3))
            delta[arm] = point - [0.162 * (2 * arm - 1), 0.565, 0.868]
            q = sim.shift(seed, delta)[arm]
            q[7:] = tripod_grip(self.targets[i], closure)
            return q

        def above(i, height):
            return pinch(i, center(i) + [0, 0, OFFSET[i] + height])

        def move(frames, label):
            # Both arms share one physics tick. The free hand stops just above its plate.
            for frame in frames:
                q = sim.target.copy()
                q[side] = frame
                q[other] = next(self.free_arm, q[other])
                yield sim.step(q, label)

        def to(goal, ticks, label):
            yield from move(joint_spline(sim.target[side], (ticks, goal)), label)

        if index == 0:
            yield from sim.move(sim.home, 6, "Settle")
        start = center(index)
        layer = self.targets[index]
        leaf = layer == "lettuce"
        # Set the pads on the flats between the cheese corners and the leaf folds.
        xy = {"cheese": (0, -0.004), "lettuce": (0.002, -0.003)}.get(layer, (0, 0))
        pick = start + [*xy, OFFSET[index]]
        grip = GRIP[index]
        open_hand = pinch(index, pick)
        closed = pinch(index, pick, grip)
        if index == 0:
            approach = joint_spline(sim.target[side], (42, above(index, 0.067)), (24, open_hand))
            yield from move(approach, "Reach")
            self.free_arm = iter(
                joint_spline(sim.target[other], (90, above(1, 0.067)), (68, above(1, 0.020)))
            )
            yield from to(closed, 18, "Pinch")
        else:
            grab = joint_spline(sim.target[side], (14, open_hand), (17, closed))
            yield from move(grab[:14], "Reach")
            yield from move(grab[14:], "Pinch")

        # Clear the rising stack in one arc. Check the pinch before descending.
        goal = np.array([*PLATE, CENTERS[index]]) - [0, 0.006, 0]
        lift, carry = 25, 37
        approach_height = 0.038 if leaf else 0.029
        arc = joint_spline(
            sim.target[side],
            (lift, pinch(index, pick + [0, 0, 0.068 + 0.014 * index], grip)),
            (carry, pinch(index, goal + [0, 0, 0.070 + OFFSET[index]], grip)),
            (18, pinch(index, goal + [0, 0, approach_height + OFFSET[index]], grip)),
        )
        yield from move(arc[:lift], "Lift")
        yield from move(arc[lift : lift + carry], "Carry")
        f = self.forces()[index, side]
        if center(index)[2] < start[2] + 0.05 or f[:3].min() < 0.1:
            raise RuntimeError("Lost grip before placing the layer")
        yield from move(arc[lift + carry :], "Lower")

        # Level the held layer about its measured center, then open the fingers.
        if leaf:
            yield from to(sim.target[side], 6, "Steady")
        cur = self.food[index].get_transforms()[0].astype(float)
        up = [0, 0, 1]
        tilt = Rotation.align_vectors(up, Rotation.from_quat(cur[3:]).apply(up))[0]
        palm = sim.palms(sim.target)[side, :3, 3]
        delta, rotation = np.zeros((2, 2, 3))
        delta[side] = goal + [0, 0, CLEARANCE[index]] + tilt.apply(palm - cur[:3]) - palm
        rotation[side] = tilt.as_rotvec()
        yield from to(sim.shift(sim.target, delta, rotation)[side], 24 if leaf else 16, "Level")
        yield from to(sim.target[side], 2, "Hold")
        release = sim.target[side].copy()
        release[7:] = tripod_grip(layer, 0)
        if leaf:
            # Follow the leaf down as the pads clear its curled edges.
            lower = np.zeros((2, 3))
            lower[side, 2] = -0.026
            release[:7] = sim.shift(sim.target, lower)[side, :7]
            easing = sim.shift(sim.target, lower * 0.72)[side]
            easing[7:] = tripod_grip(layer, grip * 0.8)
            yield from move(joint_spline(sim.target[side], (9, easing), (15, release)), "Release")
            yield from to(release, 6, "Settle")
        else:
            yield from to(release, 16, "Release")

        # Start the return arc now. The next skill continues it during the opposite pickup.
        previous = self.stack(index + 1)
        delta = np.zeros((2, 3))
        delta[side, 2] = 0.052
        clear = sim.shift(sim.target, delta)[side]
        if index + 2 < len(self.food):
            destination = ((78, above(index + 2, 0.063)), (77, above(index + 2, 0.020)))
        else:
            destination = ((66, sim.home[side]),)
        depart = joint_spline(release, (20, clear), *destination)
        if index + 1 == len(self.food):
            yield from move(depart, "Return")
        else:
            check_ticks = 25
            yield from move(depart[:check_ticks], "Clear")
            self.free_arm = iter(depart[check_ticks:])
        self.check(previous)
