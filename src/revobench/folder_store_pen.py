"""Pinch the pen near its centre and use the left index to turn the passive cover."""

import numpy as np
from pxr import Gf
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .motion import joint_spline
from .physics import BODY, STEP, show_pose

ZERO = [0, 0, 0]
# Palm inclined toward the folder, thumb above the lip and index extended underneath.
EDGE = (
    [1.563603, -0.855287, -1.071024, -1.527823, 0.256916, -0.30812, -0.027892]
    + [0.36, 0.6, 0.34, 0.38, 0.25, -0.17, 0.62, 0.24, 0.15]
    + [0.07, 1.30, 1.35, 0.96, 0.08, 1.45, 1.46, 1.21, 0.16, 1.575, 1.53, 1.17]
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
        neutral = sim.palms(q)[0, :3, :3]
        # Centre of the distal index pad in the left palm frame.
        pad = np.array([0.062094, -0.023082, 0.178773])
        low, high = sim.bounds[0, :7].T.copy()
        high[3] = -0.15

        def reach(x, y, z, angle=0):
            # Roll the forearm as the fingertip follows the free hinge.
            last = q[0, :7].copy()
            pitch = Rotation.from_euler("x", 0.16 * angle, degrees=True)
            roll = Rotation.from_euler("z", -0.32 * abs(angle), degrees=True)
            target = pitch.as_matrix() @ neutral @ roll.as_matrix()

            def error(v):
                q[0, :7] = v
                m = sim.palms(q)[0]
                tip = m[:3, :3] @ pad + m[:3, 3]
                rot = Rotation.from_matrix(m[:3, :3] @ target.T).as_rotvec()
                return np.r_[400 * (tip - [x, y, z]), rot, 0.08 * (v - last)]

            q[0, :7] = least_squares(error, last, bounds=(low, high)).x
            return q.copy()

        if opening:
            yield from sim.move(reach(-0.195, 0.48, 0.933), 115, "Approaching")
            yield from sim.move(reach(-0.195, 0.48, 0.847), 65, "Lowering")
            yield from sim.move(reach(-0.138, 0.48, 0.847), 55, "Under cover")
            x, offset, arc = -0.138, [0, -0.109, -0.037], -108
        else:
            yield from sim.move(reach(-0.194, 0.654, 0.855), 115, "Reaching back")
            yield from sim.move(reach(-0.129, 0.657, 0.847), 65, "Under cover")
            x, offset, arc = -0.129, [0, 0.068, -0.037], 139
        sweep = []
        for angle in np.linspace(0, arc, 11)[1:]:
            y, z = Rotation.from_euler("x", angle, degrees=True).apply(offset)[1:]
            sweep.append((18 if opening else 23, reach(x, 0.589 + y, 0.884 + z, angle)))
        for pose in joint_spline(sim.target, *sweep):
            yield sim.step(pose, "Opening" if opening else "Closing")
        if opening:
            yield from sim.move(reach(-0.206, 0.51, 0.993), 72, "Withdrawing")
            self.check_grip()
            if self.angle() < 1.745:
                raise RuntimeError("Cover not open")
        else:
            yield from sim.move(reach(-0.135, 0.485, 0.922), 65, "Following cover")
            yield from sim.move(reach(-0.203, 0.485, 0.932), 63, "Withdrawing")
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
