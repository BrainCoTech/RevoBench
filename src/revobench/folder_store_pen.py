"""Pinch the pen near its centre and use the left index to turn the passive cover."""

import numpy as np
from pxr import Gf
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

ZERO = [0, 0, 0]
# Side entry under the flap. Keep the last three fingers curled clear of the base.
EDGE = (
    [1.138449, -1.514202, -1.437806, -1.311973, 1.086106, 0.976469, -1.291713]
    + [0.18, 0.32, 0.2, 0.48, 0.33, -0.174366, 1.112573, 0.6028, 0.424604]
    + [0.110481, 1.55765, 1.292111, 0.8, 0.218445, 1.582995, 1.182535, 0.8]
    + [0.099067, 1.47706, 1.545282, 1.420782]
)


class FolderStorePen:
    actions = ("Lift Pen", "Open", "Store Pen", "Close")
    target = "object_1_insert_pen_pen"
    targets = (target, "Cover + pen", target, "cover")

    def __init__(self, sim):
        sim.set_hand_friction(1.2, 1)
        self.folder = sim.view.create_articulation_view("/root/mount")
        self.pen = sim.view.create_rigid_body_view("/pen")
        objs = sim.stage.GetPrimAtPath("/World/Objects")
        self.obj = objs.GetChild(self.target)
        self.cover = (
            objs.GetChild("object_0_flat_folder")
            .GetChild("Model")
            .GetChild("E_envelope_2")
            .GetAttribute("xformOp:transform")
        )
        self.closed = self.cover.Get()
        links = [n for n in sim.meta.link_names if n.startswith(("left_", "right_", "Link"))]
        self.left = np.array([n.startswith("left_") for n in links])
        self.arms = np.array([n.startswith("Link") or "hand_base" in n for n in links])
        self.pinch = [links.index(f"right_{finger}_DIP_Link") for finger in ("thumb", "index")]
        paths = ["/root/E_envelope_2", "/root/E_body_1", "/pen", "/Table"]
        self.contact = sim.view.create_rigid_contact_view(
            paths, [[f"{BODY}/{n}" for n in links]] * len(paths)
        )
        self.forces = np.zeros((len(paths), len(links)))

    def angle(self):
        return float(self.folder.get_dof_positions()[0, 0])

    def position(self):
        return self.pen.get_transforms()[0, :3]

    def show(self):
        show_pose(self.obj, self.pen.get_transforms()[0])
        rot = Gf.Rotation(Gf.Vec3d(0, 1, 0), np.rad2deg(self.angle()))
        self.cover.Set(Gf.Matrix4d().SetRotate(rot) * self.closed)

    def before_step(self):
        self.forces = np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)
        if self.forces.max() > 80 or self.forces[3, self.arms].max() > 2:
            raise RuntimeError("Contact limit")

    def lift(self, sim):
        opened = sim.home.copy()
        opened[1, :7] = (
            1.3263793,
            -0.7480499,
            -1.2193536,
            -1.3920586,
            0.9258472,
            -0.8966122,
            -0.2591644,
        )
        opened[1, 7:12] = (1.47650, 1.42669, 0.25301, -0.01208, 0.92609)
        opened[1, 12:16] = (-0.14903, 1.50357, -0.0881, 0.04839)
        opened[1, 16:] = (0, 1.37, 1.37, 1.32) * 3
        # Shift the pinch 28 mm along the barrel to balance the freely rotating pen.
        opened = sim.shift(opened, [ZERO, [-0.014, -0.02425, 0]])
        closed = opened.copy()
        closed[1, 7:12] = (1.47891, 1.42503, 0.30604, 0.01876, 0.96438)
        closed[1, 12:16] = (-0.17445, 1.55355, -0.08110, 0.15281)
        above = sim.shift(opened, [ZERO, [0, 0, 0.13]])
        yield from sim.move(above, 150, "Reaching")
        yield from sim.move(opened, 106, "Lowering")
        yield from sim.move(closed, 110, "Grasping")
        yield from sim.translate([ZERO, [0, 0, 0.15]], 140, "Lifting")
        self.check_grip()

    def check_grip(self):
        if self.position()[2] < 0.93 or self.forces[2, self.pinch].min() < 0.1:
            raise RuntimeError("Pen slipped")

    def swing(self, sim, opening):
        q = sim.target.copy()
        q[0] = EDGE
        origin = sim.palms(q)[0]
        pad = origin[:3, :3].T @ ([-0.111, 0.482, 0.84] - origin[:3, 3])
        low, high = sim.bounds[0, :7].T.copy()
        high[3] = -0.15
        if not opening:
            q[0] = sim.target[0]
            q[0, 7:12] = [0.05, 1.40, 1.25, 1.25, 1.33]

        def reach(x, y, z, ticks, label):
            # Constrain the fingertip instead of the whole palm near full extension.
            last = q[0, :7].copy()

            def error(v):
                q[0, :7] = v
                m = sim.palms(q)[0]
                tip = m[:3, :3] @ pad + m[:3, 3]
                rot = Rotation.from_matrix(m[:3, :3] @ origin[:3, :3].T).as_rotvec()
                return np.r_[400 * (tip - [x, y, z]), rot, 0.08 * (v - last)]

            q[0, :7] = least_squares(error, last, bounds=(low, high)).x
            yield from sim.move(q.copy(), ticks, label)

        if opening:
            yield from reach(-0.194, 0.48, 0.95, 156, "Approaching")
            yield from reach(-0.194, 0.48, 0.848, 85, "Lowering")
            yield from reach(-0.138, 0.48, 0.848, 60, "Under cover")
            x, offset, angles = -0.138, [0, -0.109, -0.036], [-20, -42, -65, -85, -105]
        else:
            yield from reach(-0.19, 0.64, 0.851, 120, "Reaching back")
            yield from reach(-0.126, 0.657, 0.846, 70, "Under cover")
            x, offset, angles = -0.123, [0, 0.068, -0.038], [28, 56, 84, 113, 140]
        # Sweep under the edge until gravity takes the cover past vertical.
        for angle in angles:
            y, z = Rotation.from_euler("x", angle, degrees=True).apply(offset)[1:]
            yield from reach(
                x, 0.589 + y, 0.884 + z, 45 if opening else 60, "Opening" if opening else "Closing"
            )
        if opening:
            yield from reach(-0.20, 0.51, 1.01, 72, "Withdrawing")
            self.check_grip()
            if self.angle() < 1.745:
                raise RuntimeError("Cover not open")
        else:
            yield from reach(-0.135, 0.485, 0.922, 65, "Following cover")
            yield from reach(-0.203, 0.485, 0.932, 63, "Withdrawing")
            for label in sim.move(sim.target, 50, "Settling"):
                if self.angle() > 0.0873 or self.forces[:3].sum() > 0.15:
                    raise RuntimeError("Cover not released")
                self.check_stored()
                yield label

    def check_stored(self):
        x, y, z = self.position()
        if (
            abs(x) > 0.04
            or abs(y - 0.48) > 0.06
            or not 0.823 <= z <= 0.875
            or np.linalg.norm(self.pen.get_velocities()[0, :3]) > 0.03
        ):
            raise RuntimeError("Pen outside folder")

    def store(self, sim):
        x, y, _ = self.position()
        yield from sim.translate([ZERO, [-0.006 - x, 0.48 - y, 0]], 216, "Centre pen")
        yield from sim.translate([ZERO, [0, 0, -0.126]], 115, "Lowering")
        release = sim.target.copy()
        release[1, 7:12] = (1.47507, 1.42136, 0.20916, -0.04833, 0.78714)
        release[1, 12:16] = (-0.16866, 1.47455, -0.11650, -0.17399)
        yield from sim.move(release, 54, "Releasing")
        yield from sim.translate([ZERO, [0, 0, 0.123]], 120, "Withdrawing")
        yield from sim.translate([ZERO, [0.285, -0.025, 0]], 214, "Clearing folder")
        self.check_stored()

    def run(self, sim, index):
        if index == 0:
            yield from self.lift(sim)
        elif index == 2:
            yield from self.store(sim)
        else:
            moving = touching = 0
            prev = self.angle()
            for label in self.swing(sim, index == 1):
                angle = self.angle()
                if abs(angle - prev) > 1e-5:
                    moving += 1
                    touching += int(self.forces[0, self.left].sum() > 0.1)
                prev = angle
                yield label
            if not moving or touching < 0.35 * moving:
                raise RuntimeError("Cover slipped")
