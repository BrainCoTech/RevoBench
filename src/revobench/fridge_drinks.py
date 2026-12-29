"""Take two drinks from a tabletop fridge, set them upright and push the door shut."""

import numpy as np
from scipy.spatial.transform import Rotation

from .fruit_basket import fingers
from .motion import joint_spline
from .open_fridge import GRASP, GRIP, OpenFridge
from .physics import BODY, STEP, show_pose
from .stack import ARM

PLACES = np.array([[-0.290, 0.431, 0.8225], [-0.165, 0.390, 0.8225]])


def glide(sim, *waypoints):
    frames = iter(joint_spline(sim.target, *((ticks, q) for ticks, q, _ in waypoints)))
    for ticks, _, label in waypoints:
        for _ in range(ticks):
            yield sim.step(next(frames), label)


class FridgeDrinks(OpenFridge):
    actions = ("Open Door", "Take Orange", "Take Lime", "Close Door")
    targets = ("door", "orange", "lime", "door")
    handle = np.array([-0.287, -0.087, 0.236])

    def __init__(self, sim):
        super().__init__(sim)
        paths = ["/" + n for n in self.targets[1:3]]
        self.drinks = [sim.view.create_rigid_body_view(p) for p in paths]
        self.models = [sim.stage.GetPrimAtPath("/World/Objects" + p) for p in paths]
        self.support = sim.view.create_rigid_contact_view(paths, [["/Cabinet", "/Table"]] * 2)
        tips = [f"{BODY}/left_{n}_DIP_Link" for n in ("thumb", "index", "middle")]
        self.pads = sim.view.create_rigid_contact_view(paths, [tips] * 2)
        links = [
            f"{BODY}/{n}" for n in sim.meta.link_names if n.startswith(("left_", "right_", "Link"))
        ]
        self.robot = sim.view.create_rigid_contact_view(
            ["/Door", "/Cabinet", "/Table", *paths], [links] * 5
        )
        self.shelf = self.poses()[:, :3].copy()

    def poses(self):
        return np.array([body.get_transforms()[0] for body in self.drinks])

    def show(self):
        super().show()
        for model, pose in zip(self.models, self.poses()):
            show_pose(model, pose)

    def held(self, i):
        f = np.linalg.norm(self.pads.get_contact_force_matrix(STEP)[i], axis=1)
        return (
            f[0] > 0.1
            and f[1:].max() > 0.1
            and np.linalg.norm(self.support.get_contact_force_matrix(STEP)[i]) < 0.05
        )

    def settled(self, count, *, closed=False):
        # Check the other bottle too, including while it waits inside the cabinet.
        poses = self.poses()
        speeds = np.array([b.get_velocities()[0] for b in self.drinks])
        loads = np.linalg.norm(self.support.get_contact_force_matrix(STEP), axis=2)
        target = self.shelf.copy()
        target[:count] = PLACES[:count]
        on_table = np.arange(2) < count
        return (
            (closed or self.angle() >= 75)
            and self.released(closed=closed)
            and np.linalg.norm(self.robot.get_contact_force_matrix(STEP)) < 0.05
            and np.linalg.norm(poses[:, :2] - target[:, :2], axis=1).max() < 0.018
            and abs(poses[:, 2] - target[:, 2]).max() < 0.002
            and Rotation.from_quat(poses[:, 3:]).as_matrix()[:, 2, 2].min() > 0.997
            and np.all((loads[:, 1] > 0.5) == on_table)
            and np.all((loads[:, 0] > 0.5) == ~on_table)
            and np.linalg.norm(speeds[:, :3], axis=1).max() < 0.015
            and np.linalg.norm(speeds[:, 3:], axis=1).max() < 0.12
        )

    @staticmethod
    def rest_left(sim):
        return sim.shift(sim.home, [[-0.12, 0.01, 0.03], [0] * 3])[0]

    def open_door(self, sim):
        # Seed the elbow-down reach and keep the left hand clear of both landing spots.
        seed = sim.target.copy()
        seed[1, 2] += 0.65
        ready = self.reach(sim, 0, [0.32, -0.215, 0.035], seed=seed)
        ready[0] = self.rest_left(sim)
        reach = self.reach(sim, 0, [0.124, -0.178, 0], seed=ready)
        align = self.reach(sim, 0, [0.106, -0.139, 0], seed=reach)
        hook = self.reach(sim, 0, [0.044, -0.134, 0], seed=align)
        yield from glide(
            sim,
            (56, ready, "Prepare"),
            (45, reach, "Reach"),
            (19, align, "Align"),
            (24, hook, "Hook"),
        )
        yield from sim.move(self.reach(sim, 0, GRIP, GRASP), 20, "Grip")
        yield from self.pull(sim, 80, 144)
        release = self.reach(sim, 80, [0.054, -0.137, 0])
        clear = self.reach(sim, 80, [0.104, -0.135, 0], seed=release)
        yield from glide(sim, (15, release, "Release"), (26, clear, "Clear handle"))
        yield from sim.move(sim.target, 28, "Check door")

    def take(self, sim, i):
        if not self.settled(i):
            raise RuntimeError("Check the door and bottles first")
        seed = sim.target.copy()
        seed[0, :7] = ARM
        start = self.poses()[i, :3].astype(float)
        place = PLACES[i]

        def pinch(point, grip=0):
            q = sim.shift(seed, [point - [-0.162, 0.565, 0.868], [0, 0, 0]])
            q[0, 7:] = fingers(grip, tuck=True)
            return q

        def level(height):
            # Correct tilt about the measured bottle base before opening the hand.
            p = self.poses()[i]
            up = [0, 0, 1]
            tilt = Rotation.align_vectors(up, Rotation.from_quat(p[3:]).apply(up))[0]
            palm = sim.palms(sim.target)[0, :3, 3]
            delta = place + [0, 0, height] + tilt.apply(palm - p[:3]) - palm
            return sim.shift(sim.target, [delta, [0] * 3], [tilt.as_rotvec(), [0] * 3])

        # Pinch higher on the neck to clear the index knuckle during the lift.
        pick = start + [0, 0, 0.104 if i else 0.103]
        # Pause between drinks over the table, already facing the next bottle.
        ready = pinch(np.array([-0.136, 0.397, 1.057]))
        approach = [] if i else [(65, ready, "Approach")]
        yield from glide(
            sim,
            *approach,
            (48 if i else 29, pinch(start + [0, -0.15, 0.179]), "Align"),
            (34, pinch(start + [0, 0, 0.179]), "Reach inside"),
            (38, pinch(pick), "Lower"),
        )
        grip = 0.77
        yield from sim.move(pinch(pick, grip), 24, "Grasp")
        lift, pull = 27, 48
        transfer = glide(
            sim,
            (lift, pinch(pick + [0, 0, 0.060], grip), "Lift"),
            (pull, pinch(pick + [0, -0.176, 0.058], grip), "Pull out"),
            (52, pinch(place + [0, 0, 0.195], grip), "Carry"),
            (25, pinch(place + [0, 0, 0.136], grip), "Lower"),
        )
        for tick, label in enumerate(transfer, 1):
            if tick == lift and (self.poses()[i, 2] < start[2] + 0.035 or not self.held(i)):
                raise RuntimeError("Bottle did not clear the shelf")
            if tick == lift + pull and (self.poses()[i, 1] > 0.51 or not self.held(i)):
                raise RuntimeError("Bottle slipped during removal")
            yield label
        if not self.held(i):
            raise RuntimeError("Bottle slipped before placement")
        yield from sim.move(level(0.004), 23, "Set down")
        yield from sim.move(sim.target, 5, "Balance")
        release = sim.target.copy()
        release[0, 7:] = fingers(0, tuck=True)
        yield from sim.move(release, 20, "Release")
        clear = sim.shift(release, [[0, 0, 0.137], [0] * 3])
        if i == 0:
            yield from glide(sim, (36, clear, "Withdraw"), (36, ready, "Ready for lime"))
        else:
            rest = sim.target.copy()
            rest[0] = self.rest_left(sim)
            yield from glide(sim, (36, clear, "Withdraw"), (54, rest, "Return"))
        yield from sim.move(sim.target, 10, "Check bottles")

    def close_door(self, sim):
        if not self.settled(2):
            raise RuntimeError("Set both bottles on the table first")
        start = self.angle()
        # Re-engage the bar from the side. The thumb pad pushes it shut
        # while the curled fingers stay clear of the door panel.
        grip = GRASP.copy()
        grip[:5] = [1.35, 1.26, 0.56, 0.46, 0.23]
        push = [0.064, -0.132, 0]
        curl = sim.target.copy()
        curl[1, 7:] = grip
        yield from glide(
            sim,
            (24, curl, "Curl fingers"),
            (44, self.reach(sim, start, push, grip), "Reach handle"),
        )
        touching = 0
        for t in np.arange(1, 161) / 160:
            angle = start - start * t * t * (3 - 2 * t)
            yield sim.step(self.reach(sim, angle, push, grip), "Close")
            touching += self.grip_forces().sum() > 0.05
        if touching < 24 or self.angle() > 4:
            raise RuntimeError("Lost the handle")
        release = self.reach(sim, 2, [0.095, -0.138, 0], GRASP)
        withdraw = self.reach(sim, 0, [0.124, -0.178, 0], seed=release)
        clear = self.reach(sim, 0, [0.32, -0.215, 0.035], seed=withdraw)
        yield from glide(
            sim,
            (24, release, "Release"),
            (30, withdraw, "Withdraw"),
            (50, clear, "Clear bottles"),
            (61, sim.home, "Return"),
        )
        for label in sim.move(sim.home, 24, "Check door"):
            if not self.released(closed=True):
                raise RuntimeError("Door did not stay shut")
            yield label

    def run(self, sim, index):
        closing = index == 3
        if index == 0:
            motion = self.open_door(sim)
        elif closing:
            before = self.poses()[:, :3].copy()
            motion = self.close_door(sim)
        else:
            motion = self.take(sim, index - 1)
        for label in motion:
            forces = np.linalg.norm(self.robot.get_contact_force_matrix(STEP), axis=2).sum(axis=1)
            if forces[1:3].max() > 2 or forces.max() > 50:
                raise RuntimeError("Unexpected contact with fridge or table")
            if closing and np.linalg.norm(self.poses()[:, :3] - before, axis=1).max() > 0.002:
                raise RuntimeError("Bottle moved while closing the door")
            yield label
        if not self.settled(min(index, 2), closed=closing):
            raise RuntimeError("Check door angle and bottle support")
