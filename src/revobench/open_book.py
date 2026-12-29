"""Take a hardback from the shelf, set it down and turn the front section at the fore edge."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .motion import forward, joint_spline
from .physics import BODY, STEP, show_pose

READING = np.array([0.054, 0.345, 0.8465])
# Line up the four pads along each edge with the thumbs clear of the boards.
FINGERS = (
    0.55, 0.85, 0.6, 0.48, 0.29,
    -0.1625, 0.3712085, 0.0264755, 0.1070863,
    -0.2365239, -0.0676302, 1.2508226, -0.31,
    -0.3020823, -0.0805, 1.3477269, -0.31,
    -0.3503626, -0.0072655, 1.1536532, -0.31,
)
TOUCH = np.array([
    [0.4328338, -0.6157961, -0.20658, -1.9656789, -2.4392342, 0.558577, 1.1929534, *FINGERS],
    [0.4358101, -0.6149716, -0.2096166, -1.9662435, -2.4359415, 0.5606767, 1.1890749, *FINGERS],
])
GRIP = -0.014


class OpenBook:
    robot = "tabletop_revotron"
    actions = ("Take Book", "Set Down", "Open")
    targets = ("book", "book", "cover")
    target = targets[0]

    def __init__(self, sim):
        self.sim = sim
        self.previous = sim.target.copy()
        self.drive = np.empty((1, sim.ids.size), np.float32)
        self.instances = np.array([0], np.int32)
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

    def before_step(self):
        """Interpolate the 60 Hz joint commands over the eight PhysX substeps."""
        sim = self.sim
        fraction = (sim.clock % 8 + 1) / 8
        self.drive[0, sim.ids] = self.previous + (sim.target - self.previous) * fraction
        sim.hand.set_dof_position_targets(self.drive, self.instances)
        if fraction == 1:
            self.previous = sim.target.copy()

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

    def hands(self, sim, xyz, yaw, gap, *, side=None):
        local = self.local.copy()
        local[:, 2] += 0.0025
        # The paper at the right edge is recessed 4 mm from the board.
        local[:, 0] += [-gap, gap - 0.004]
        target = Rotation.from_euler("z", yaw).apply(local) + xyz
        if side is not None:
            target[1 - side] = self.palms[1 - side]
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
        yield from sim.translate([[0, 0, 0.036]] * 2, 48, "Lifting")
        for label in sim.translate([[0.012, -0.18, 0.009]] * 2, 80, "Pulling"):
            if not self.held():
                raise RuntimeError("Book slipped")
            yield label
        if self.poses()[0, 1] > 0.39:
            raise RuntimeError("Book still on shelf")

    def place(self, sim):
        raised = self.hands(sim, [*READING[:2], 0.92], 0, GRIP)
        for label in sim.move(raised, 56, "Centering"):
            if not self.held():
                raise RuntimeError("Book slipped")
            yield label
        delta = READING + [0, 0, 0.004] - self.poses()[0, :3]
        yield from sim.translate([delta] * 2, 48, "Lowering")
        release = sim.shift(sim.target, [[-0.048, 0, 0.004], [0.048, 0, 0.004]])
        yield from sim.move(release, 38, "Releasing")
        # Stay beside the book while it settles, ready to brace and turn.
        yield from sim.translate([[0, 0, 0.045], [0.012, -0.038, 0.045]], 38, "Clearing")

    def cover_reach(self, sim, base, *, side, pad, pitch, offset=0, slide=0, fingers=FINGERS):
        """Track the turning fingertips relative to the spine, bracing with the other hand.

        The pad is in the palm frame. For each degree of the sweep, pitch
        rotates the wrist in degrees and slide advances along the spine in metres.
        """
        q = TOUCH.copy()
        brace = 1 - side
        q[side, 7:] = fingers
        neutral = sim.palms(q)[side, :3, :3]
        rot = Rotation.from_quat(base[3:])
        origin = base[:3] + rot.apply([-0.075, offset, 0])
        yaw = rot.as_euler("xyz")[2]
        low, high = sim.bounds[side, :7].T.copy()
        high[3] = -0.15  # Keep the elbow bent.
        links, axes, hand = sim.arms[side]

        def reach(x, z, gap, lift=0, turn=0):
            center = base[:3] + [0, 0, lift]
            q[brace] = self.hands(sim, center, yaw, gap, side=brace)[brace]
            goal = origin + rot.apply([x, slide * turn, z])
            wrist = rot * Rotation.from_euler("y", turn * pitch, degrees=True)
            alignment = wrist.as_matrix() @ neutral
            last = q[side, :7].copy()

            def error(v):
                arm = forward(links, axes, v - sim.home[side, :7])
                palm = arm[-1] @ hand
                pos = palm[:3, :3] @ pad + palm[:3, 3]
                angle = Rotation.from_matrix(palm[:3, :3] @ alignment.T).as_rotvec()
                elbow = max(0, arm[3, 2, 3] - 1.225)
                return np.r_[400 * (pos - goal), angle, 45 * elbow, 0.06 * (v - last)]

            q[side, :7] = least_squares(error, last, bounds=(low, high)).x
            return q.copy()

        return reach

    def open(self, sim):
        if not self.settled(False):
            raise RuntimeError("Place book first")
        # Start against the page block just below the board, then roll the pads
        # around the edge. Retract the left brace before the section passes it.
        reach = self.cover_reach(
            sim, self.poses()[0], side=1, pad=[0.04178, -0.023325, 0.19063], pitch=-0.28
        )
        yield from sim.move(reach(0.171, 0.022, 0.019, 0.011), 48, "Reaching")
        yield from sim.move(reach(0.154, 0.011, 0.003), 26, "Aligning")
        yield from sim.move(reach(0.142, 0.011, -0.004), 30, "Hooking")
        sweep = []
        for angle in (8, 17, 27, 38, 50, 62, 74, 86, 99, 112):
            radius = 0.142 if angle < 17 else 0.146 if angle <= 27 else 0.151
            height = 0.011 if angle <= 38 else 0.004
            x, _, z = Rotation.from_euler("y", -angle, degrees=True).apply([radius, 0, height])
            gap = -0.004 if angle <= 27 else min(0.195, (angle - 27) * 0.003)
            sweep.append((19, reach(x, z, gap, min(0.075, max(0, gap * 0.55)), angle)))
        braced = touching = 0
        for pose in joint_spline(sim.target, *sweep):
            label = sim.step(pose, "Turning")
            forces = self.forces()
            braced += forces[:2, 0].sum() > 0.05
            touching += forces[1, 1] > 0.02
            yield label
        if braced < 5 or touching < 45 or self.angle() < 90:
            raise RuntimeError("Cover slipped")
        clear = reach(0.022, 0.141, 0.195, 0.075, 80)
        withdraw = reach(0.168, 0.085, 0.195, 0.075, 40)
        for pose in joint_spline(sim.target, (42, clear), (60, withdraw), (136, sim.home)):
            yield sim.step(pose, "Withdrawing")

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
