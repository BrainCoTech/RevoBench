"""Bilateral extraction and placement, then lift the overhanging cover at the reader's edge."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .carton import TOUCH
from .folder_store_pen import EDGE
from .physics import BODY, STEP, show_pose

READING = np.array([0.054, 0.345, 0.8545])
GRIP = -0.014


class OpenBook:
    actions = ("Take Book", "Set Down", "Open")
    targets = ("book", "book", "cover")
    target = targets[0]

    def __init__(self, sim):
        sim.set_hand_friction(1.2, 1.0)
        names = ("book", "cover")
        self.models = [sim.stage.GetPrimAtPath("/World/Objects/" + n) for n in names]
        self.bodies = [sim.view.create_rigid_body_view("/" + n) for n in names]
        self.palms = sim.palms(TOUCH)[:, :3, 3]
        # Center the four lower pads on each side of the closed 150 mm volume.
        self.local = self.palms - [0, 0.419, 0.905]
        self.local[:, 0] += [0.075, -0.075]
        links = [n for n in sim.meta.link_names if n.startswith(("left_", "right_", "Link"))]
        self.sides = [np.array([n.startswith(side) for n in links]) for side in ("left_", "right_")]
        paths = ["/book", "/cover", "/Table", "/Shelf"]
        self.contact = sim.view.create_rigid_contact_view(
            paths, [[f"{BODY}/{n}" for n in links]] * len(paths)
        )
        self.support = sim.view.create_rigid_contact_view(paths[:2], [paths[2:]] * 2)

    def poses(self):
        return np.array([b.get_transforms()[0] for b in self.bodies])

    def show(self):
        for model, pose in zip(self.models, self.poses()):
            show_pose(model, pose)

    def angle(self):
        base, cover = Rotation.from_quat(self.poses()[:, 3:])
        return np.degrees((base.inv() * cover).magnitude())

    def forces(self):
        f = np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)
        return np.column_stack([f[:, side].sum(1) for side in self.sides])

    def held(self):
        return (
            self.forces()[:2].sum(0).min() > 0.3
            and np.linalg.norm(self.support.get_contact_force_matrix(STEP)) < 0.1
            and self.poses()[0, 2] > 0.885
            and self.angle() < 9
        )

    def settled(self, opened):
        support = np.linalg.norm(self.support.get_contact_force_matrix(STEP), axis=-1)
        velocity = np.array([b.get_velocities()[0] for b in self.bodies])
        return (
            np.linalg.norm(self.poses()[0, :3] - READING) < 0.02
            and abs(self.angle() - (180 if opened else 0)) < 4
            and support[0, 0] > 0.3
            and (not opened or support[1, 0] > 0.15)
            and support[:, 1].sum() < 0.05
            and self.forces().sum() < 0.05
            and np.linalg.norm(velocity[:, :3], axis=1).max() < 0.02
            and np.linalg.norm(velocity[:, 3:], axis=1).max() < 0.15
        )

    def hands(self, sim, xyz, yaw, gap):
        local = self.local.copy()
        local[:, 0] += [-gap, gap]
        target = Rotation.from_euler("z", yaw).apply(local) + xyz
        return sim.shift(TOUCH, target - self.palms, [0, 0, yaw])

    def take(self, sim):
        p = self.poses()[0]
        xyz = p[:3]
        yaw = Rotation.from_quat(p[3:]).as_euler("xyz")[2]
        ready = self.hands(sim, [0, 0.38, 0.981], 0, 0.048)
        via = 0.55 * sim.home + 0.45 * ready
        via[:, 1] += 0.64
        yield from sim.move(via, 70, "Raising hands")
        yield from sim.move(ready, 78, "Preparing")
        yield from sim.move(self.hands(sim, xyz + [0, 0, 0.029], yaw, 0.036), 65, "Reaching")
        yield from sim.move(self.hands(sim, xyz, yaw, 0.032), 30, "Aligning")
        yield from sim.move(self.hands(sim, xyz, yaw, GRIP), 46, "Gripping")
        yield from sim.translate([[0, 0, 0.024]] * 2, 36, "Lifting")
        for label in sim.translate([[0.012, -0.18, 0.009]] * 2, 88, "Pulling"):
            if not self.held():
                raise RuntimeError("Book slipped")
            yield label
        if self.poses()[0, 1] > 0.39:
            raise RuntimeError("Book still on shelf")

    def place(self, sim):
        raised = self.hands(sim, [*READING[:2], 0.92], 0, GRIP)
        for label in sim.move(raised, 68, "Centering"):
            if not self.held():
                raise RuntimeError("Book slipped")
            yield label
        delta = READING + [0, 0, 0.0015] - self.poses()[0, :3]
        yield from sim.translate([delta] * 2, 48, "Lowering")
        release = self.hands(sim, READING + [0, 0, 0.0025], 0, 0.039)
        yield from sim.move(release, 38, "Releasing")
        yield from sim.translate([[0, 0, 0.095]] * 2, 38, "Withdrawing")
        yield from sim.move(sim.home, 86, "Returning")

    def open(self, sim):
        if not self.settled(False):
            raise RuntimeError("Place book first")
        q = sim.target.copy()
        q[1] = EDGE
        initial = sim.palms(q)[1]
        pad = initial[:3, :3].T @ ([0.111, 0.482, 0.840] - initial[:3, 3])
        base = self.poses()[0]
        rot = Rotation.from_quat(base[3:])
        origin = base[:3] + rot.apply([-0.075, -0.102, 0])
        turn = rot * Rotation.from_euler("xyz", [-15, -5, -35], degrees=True)
        alignment = turn.as_matrix() @ initial[:3, :3]
        low, high = sim.bounds[1, :7].T.copy()
        high[3] = -0.15

        def brace(gap, lift=0):
            yaw = rot.as_euler("xyz")[2]
            q[0] = self.hands(sim, base[:3] + [0, 0, lift], yaw, gap)[0]

        def reach(x, z, ticks, label):
            # Track the index pad in the book frame, allowing wrist rotation near arm limits.
            goal = origin + rot.apply([x, 0, z])
            last = q[1, :7].copy()

            def error(v):
                q[1, :7] = v
                m = sim.palms(q)[1]
                pos = m[:3, :3] @ pad + m[:3, 3]
                angle = Rotation.from_matrix(m[:3, :3] @ alignment.T).as_rotvec()
                return np.r_[400 * (pos - goal), angle, 0.08 * (v - last)]

            q[1, :7] = least_squares(error, last, bounds=(low, high)).x
            yield from sim.move(q.copy(), ticks, label)

        brace(0.057, 0.087)
        yield from reach(0.212, 0.094, 105, "Reaching")
        brace(0.018)
        yield from reach(0.201, -0.009, 48, "Aligning")
        brace(-0.001)
        yield from reach(0.129, -0.009, 40, "Hooking")
        # Clear the left hand before the page passes vertical and falls under gravity.
        braced = touching = 0
        for angle, gap, lift in (
            (18, -0.001, 0),
            (40, 0.033, 0),
            (62, 0.123, 0.05),
            (86, 0.16, 0.11),
            (109, 0.16, 0.11),
        ):
            brace(gap, lift)
            x, _, z = Rotation.from_euler("y", -angle, degrees=True).apply([0.128, 0, -0.012])
            for label in reach(x, z, 28, "Turning"):
                forces = self.forces()
                braced += forces[:2, 0].sum() > 0.05
                touching += forces[1, 1] > 0.02
                yield label
        if braced < 5 or touching < 45 or self.angle() < 90:
            raise RuntimeError("Cover slipped")
        yield from reach(-0.028, 0.172, 37, "Clearing")
        yield from reach(0.164, 0.14, 54, "Withdrawing")
        yield from sim.move(sim.home, 92, "Returning")

    def run(self, sim, index):
        for label in (self.take, self.place, self.open)[index](sim):
            f = self.forces()
            if f.max() > 60 or f[2:].max() > 5:
                raise RuntimeError("Contact limit")
            yield label
        if index:
            for label in sim.move(sim.target, 24, "Checking"):
                if not self.settled(index == 2):
                    raise RuntimeError("Book not settled")
                yield label
