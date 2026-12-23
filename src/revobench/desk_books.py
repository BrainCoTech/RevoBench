"""Close the reading copy, then stack all three books on the desk shelf."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .folder_store_pen import EDGE
from .open_book import GRIP, OpenBook
from .physics import BODY, STEP, show_pose

# Body indices of the closed volumes, then the shelf coordinates of each layer.
VOLUMES = (0, 2, 3)
SHELF = np.array([[0, 0.55, z] for z in (0.8795, 0.9395, 0.9955)])


class DeskBooks:
    actions = ("Close Book", "Shelve Orbit", "Shelve Atlas", "Shelve Alpine")
    targets = ("cover", "book", "atlas", "alpine")
    target = targets[0]

    def __init__(self, sim):
        self.book = OpenBook(sim)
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
        # Mirror the reading skill around the spine. The loose volumes leave the
        # near edge clear for the left index pad while the right hand braces.
        q = sim.target.copy()
        q[0] = EDGE
        initial = sim.palms(q)[0]
        pad = initial[:3, :3].T @ ([-0.111, 0.482, 0.840] - initial[:3, 3])
        base = self.poses()[0]
        rot = Rotation.from_quat(base[3:])
        origin = base[:3] + rot.apply([-0.075, -0.102, 0])
        turn = rot * Rotation.from_euler("xyz", [-15, 5, 35], degrees=True)
        alignment = turn.as_matrix() @ initial[:3, :3]
        low, high = sim.bounds[0, :7].T.copy()
        high[3] = -0.15

        def brace(gap, lift=0):
            yaw = rot.as_euler("xyz")[2]
            q[1] = self.book.hands(sim, base[:3] + [0, 0, lift], yaw, gap)[1]

        def reach(x, z, ticks, label):
            goal = origin + rot.apply([x, 0, z])
            last = q[0, :7].copy()

            def error(v):
                q[0, :7] = v
                m = sim.palms(q)[0]
                pos = m[:3, :3] @ pad + m[:3, 3]
                angle = Rotation.from_matrix(m[:3, :3] @ alignment.T).as_rotvec()
                return np.r_[400 * (pos - goal), angle, 0.08 * (v - last)]

            q[0, :7] = least_squares(error, last, bounds=(low, high)).x
            yield from sim.move(q.copy(), ticks, label)

        brace(0.057, 0.087)
        yield from reach(-0.212, 0.094, 105, "Reaching")
        brace(0.018)
        yield from reach(-0.201, -0.046, 48, "Aligning")
        brace(-0.001)
        yield from reach(-0.129, -0.046, 40, "Hooking")
        braced = turning = 0
        for angle, gap, lift in (
            (18, -0.001, 0),
            (40, 0.033, 0),
            (62, 0.055, 0.05),
            (86, 0.087, 0.11),
            (109, 0.087, 0.11),
        ):
            brace(gap, lift)
            x, _, z = Rotation.from_euler("y", angle, degrees=True).apply([-0.128, 0, -0.044])
            for label in reach(x, z, 28, "Turning"):
                forces = self.book.forces()
                braced += forces[0, 1] > 0.05
                turning += forces[1, 0] > 0.02
                yield label
        if braced < 3 or turning < 45 or self.book.angle() > 90:
            raise RuntimeError("Cover slipped")
        yield from reach(0.028, 0.172, 37, "Clearing")
        yield from reach(-0.164, 0.14, 54, "Withdrawing")
        yield from sim.move(sim.home, 92, "Returning")

    def shelve(self, sim, index):
        self.check_stack(index - 1)
        body = VOLUMES[index - 1]
        pose = self.poses()[body]
        xyz = pose[:3]
        yaw = Rotation.from_quat(pose[3:]).as_euler("xyz")[2]
        hands = self.book.hands
        goal = SHELF[index - 1]

        ready = hands(sim, [0, 0.35, 0.989], 0, 0.048)
        via = 0.55 * sim.home + 0.45 * ready
        via[:, 1] += 0.64
        yield from sim.move(via, 70, "Raising hands")
        yield from sim.move(ready, 78, "Preparing")
        yield from sim.move(hands(sim, xyz + [0, 0, 0.074], yaw, 0.032), 65, "Reaching")
        yield from sim.move(hands(sim, xyz, yaw, 0.026), 46, "Aligning")
        yield from sim.move(hands(sim, xyz, yaw, -0.001), 45, "Touching")
        yield from sim.move(hands(sim, xyz, yaw, GRIP), 36, "Gripping")
        height = max(0.975, goal[2] + 0.041)
        yield from sim.translate([[0, 0, 0.936 - xyz[2]]] * 2, 64, "Lifting")
        yield from sim.move(hands(sim, [xyz[0] * 0.6, xyz[1], height], yaw, GRIP), 55, "Raising")
        # Keep both hands on the volume and clear of every other support in transit.
        held = slice(0, 2) if index == 1 else slice(body, body + 1)
        for label in sim.move(hands(sim, [*goal[:2], height], 0, GRIP), 128, "Carrying"):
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
        release = hands(sim, goal + [0, 0, 0.0025], 0, 0.036)
        yield from sim.move(release, 40, "Releasing")
        yield from sim.translate([[0, -0.115, 0.081]] * 2, 68, "Withdrawing")
        yield from sim.move(sim.home, 95, "Returning")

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
        for label in sim.move(sim.home, 24, "Checking"):
            self.check_stack(index)
            yield label
