"""Close the reading copy, then stack all three books on the desk shelf."""

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import joint_spline
from .open_book import GRIP, OpenBook
from .physics import BODY, STEP, show_pose

# Body indices of the closed volumes, then the shelf coordinates of each layer.
VOLUMES = (0, 2, 3)
SHELF = np.array([[0, 0.55, z] for z in (0.8715, 0.9235, 0.9795)])


class DeskBooks:
    robot = OpenBook.robot
    actions = ("Close Book", "Shelve Orbit", "Shelve Atlas", "Shelve Alpine")
    targets = ("cover", "book", "atlas", "alpine")
    target = targets[0]

    def __init__(self, sim):
        self.book = OpenBook(sim)
        self.before_step = self.book.before_step
        extra = ["/atlas", "/alpine"]
        self.models = [sim.stage.GetPrimAtPath("/World/Objects" + n) for n in extra]
        self.bodies = [sim.view.create_rigid_body_view(n) for n in extra]
        links = [n for n in sim.meta.link_names if n.startswith(("left_", "right_", "Link"))]
        self.contact = sim.view.create_rigid_contact_view(
            extra, [[f"{BODY}/{n}" for n in links]] * 2
        )
        self.support = sim.view.create_rigid_contact_view(
            ["/book", "/cover", *extra], [["/Shelf", "/cover", *extra, "/Table"]] * 4
        )

    def show(self):
        self.book.show()
        for model, body in zip(self.models, self.bodies):
            show_pose(model, body.get_transforms()[0])

    def poses(self):
        return np.array([b.get_transforms()[0] for b in self.book.bodies + self.bodies])

    def loads(self):
        return np.linalg.norm(self.support.get_contact_force_matrix(STEP), axis=-1)

    def forces(self):
        f = np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)
        extra = np.column_stack([f[:, side].sum(1) for side in self.book.sides])
        orbit = self.book.forces()
        return np.vstack((orbit[:2], extra, orbit[2:]))

    def close(self, sim):
        if self.book.angle() < 175:
            raise RuntimeError("Expected an open book")
        # Scoop under the near corner with three curled fingers. Move along
        # the spine as the cover rises to keep supporting it through vertical.
        hook = [
            0.24, 0.15, 0.34, 0.38, 0.25,
            0.08, 0.57, 0.84, 0.53,
            0.02, 0.78, 0.99, 0.32,
            -0.025, 0.75, 1.12, 0.4,
            -0.11, 0.70, 1.04, 0.4,
        ]
        reach = self.book.cover_reach(
            sim,
            self.poses()[0],
            side=0,
            pad=[0.073425, -0.017671, 0.134924],
            pitch=0.1,
            offset=-0.068,
            slide=0.00045,
            fingers=hook,
        )
        ready = reach(-0.215, 0.018, 0.036, 0.065)
        via = (sim.home + ready) / 2
        via[0, 1] += 0.55
        via[0, 0] -= 0.31
        for pose in joint_spline(sim.target, (70, via), (68, ready)):
            yield sim.step(pose, "Reaching")
        yield from sim.move(reach(-0.193, -0.031, 0.015), 45, "Aligning")
        yield from sim.move(reach(-0.131, -0.029, -0.002), 43, "Hooking")
        sweep = []
        for angle in (10, 20, 30, 40, 50, 60, 72, 85, 99, 113):
            x, _, z = Rotation.from_euler("y", angle, degrees=True).apply([-0.131, 0, -0.027])
            gap = -0.002 if angle <= 30 else min(0.045, (angle - 30) * 0.001)
            sweep.append((19, reach(x, z, gap, max(gap, 0), angle)))
        braced = turning = 0
        for pose in joint_spline(sim.target, *sweep):
            label = sim.step(pose, "Turning")
            forces = self.book.forces()
            braced += forces[0, 1] > 0.05
            turning += forces[1, 0] > 0.02
            yield label
        if braced < 3 or turning < 45 or self.book.angle() > 90:
            raise RuntimeError("Cover slipped")
        yield from sim.move(reach(-0.023, 0.158, 0.045, 0.045, 100), 42, "Clearing")
        yield from sim.move(reach(-0.164, 0.11, 0.045, 0.045, 50), 64, "Withdrawing")
        yield from sim.move(self.book.hands(sim, [0, 0.38, 0.976], 0, 0.048), 72, "Preparing")

    def shelve(self, sim, index):
        self.check_stack(index - 1)
        body = VOLUMES[index - 1]
        pose = self.poses()[body]
        xyz = pose[:3]
        yaw = Rotation.from_quat(pose[3:]).as_euler("xyz")[2]
        hands = self.book.hands
        goal = SHELF[index - 1]

        clear = 0.04 if index == 1 else 0.069
        yield from sim.move(hands(sim, xyz + [0, 0, clear], yaw, 0.030), 60, "Reaching")
        yield from sim.move(hands(sim, xyz, yaw, 0.024), 44, "Aligning")
        yield from sim.move(hands(sim, xyz, yaw, -0.001), 32, "Touching")
        yield from sim.move(hands(sim, xyz, yaw, GRIP), 34, "Gripping")
        height = max(0.956, goal[2] + 0.045)
        lift = xyz + [0, 0, 0.021 if index == 1 else 0.055]
        yield from sim.move(hands(sim, lift, yaw, GRIP), 36 if index == 1 else 55, "Lifting")
        approach_y = (xyz[1] + 0.049, xyz[1], 0.414)[index - 1]
        raised = np.array([xyz[0] * 0.62, approach_y, height])
        overhead = hands(sim, raised, yaw * 0.72, GRIP)
        if index == 1:
            yield from sim.move(overhead, 56, "Raising")
        else:
            # Lift clear of the overhanging shelf stack before translating inward.
            via = [xyz[0], xyz[1] - 0.010, height - 0.030] if index == 2 else [0.066, 0.353, 0.989]
            vertical = hands(sim, via, yaw, GRIP)
            for target in joint_spline(sim.target, (46, vertical), (46, overhead)):
                yield sim.step(target, "Raising")
        # Keep both hands on the volume and clear of every other support in transit.
        held = slice(0, 2) if index == 1 else slice(body, body + 1)
        above_shelf = np.array([*goal[:2], height])
        arc = []
        for t in (0.25, 0.5, 0.75, 1.0):
            point = (1 - t) * raised + t * above_shelf
            arc.append((24, hands(sim, point, yaw * 0.72 * (1 - t), GRIP)))
        for target in joint_spline(sim.target, *arc):
            label = sim.step(target, "Carrying")
            if (
                self.forces()[held].sum(0).min() <= 0.3
                or self.loads()[held].max() > 0.1
                or self.poses()[body, 2] < xyz[2] + 0.03
                or self.book.angle() > 9
            ):
                raise RuntimeError("Book slipped")
            yield label
        delta = goal + [0, 0, 0.0045] - self.poses()[body, :3]
        yield from sim.translate([delta] * 2, 60, "Lowering")
        release = sim.shift(sim.target, [[-0.048, 0, 0.004], [0.048, 0, 0.004]])
        yield from sim.move(release, 40, "Releasing")
        ready = hands(sim, [0, 0.38, 0.976], 0, 0.048)
        yield from sim.move(ready, 72, "Withdrawing")
        if index == len(VOLUMES):
            via = 0.55 * sim.home + 0.45 * ready
            via[:, 1] += 0.64
            for target in joint_spline(sim.target, (78, via), (70, sim.home)):
                yield sim.step(target, "Returning")

    def check_stack(self, count):
        """Recheck the entire stack after release, including earlier layers."""
        loads = self.loads()
        pose = self.poses()
        velocity = np.array([b.get_velocities()[0] for b in self.book.bodies + self.bodies])
        if (
            self.book.angle() > 4
            or self.forces().sum() > 0.05
            or np.linalg.norm(velocity[:, :3], axis=1).max() > 0.02
            or np.linalg.norm(velocity[:, 3:], axis=1).max() > 0.15
        ):
            raise RuntimeError("Books not closed and settled")
        if not count and loads[0, 3] < 0.3:
            raise RuntimeError("Reading copy shifted off Alpine")
        for level, body in enumerate(VOLUMES[:count]):
            if (
                np.linalg.norm(pose[body, :3] - SHELF[level]) > 0.018
                or Rotation.from_quat(pose[body, 3:]).magnitude() > 0.07
                or loads[body, level] < 0.3
            ):
                raise RuntimeError("Book not supported in stack")
        for body in VOLUMES[max(1, count) :]:
            if loads[body, -1] < 0.3:
                raise RuntimeError("Loose book moved off table")

    def run(self, sim, index):
        action = self.close(sim) if index == 0 else self.shelve(sim, index)
        for label in action:
            forces = self.forces()
            if forces.max() > 60 or forces[4:].max() > 5:
                raise RuntimeError("Contact limit")
            yield label
        for label in sim.move(sim.target, 24, "Checking"):
            self.check_stack(index)
            yield label
