"""Store a rollerball with a tripod grasp and scoop the unlatched folio open and shut."""

import numpy as np
from pxr import UsdGeom
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .insert_pen import OPEN, TOUCH
from .motion import joint_spline
from .physics import BODY, STEP, show_pose
from .tabletop.safety import RIGID_MM, reporting_links, require

ZERO = [0, 0, 0]
# Palm inclined toward the folder, thumb above the lip and index extended underneath.
EDGE = (
    [1.563603, -0.855287, -1.071024, -1.527823, 0.256916, -0.30812, -0.027892]
    + [0.36, 0.6, 0.34, 0.38, 0.25, 0.085, 0.62, 0.24, 0.15]
    + [-0.05, 1.30, 1.35, 0.96, -0.145, 1.45, 1.46, 1.21, -0.232, 1.51, 1.53, 1.17]
)
PICK = (1.1840914, -0.4259456, -0.6730986, -1.6466942, 0.5051089, -0.4132458, -0.1234824)


def pen_hull(model):
    """All exposed extrema including the clip, crown, ribs and writing point."""
    cache = UsdGeom.XformCache()
    vertices = []
    for mesh in model.GetChildren():
        points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get(), float)
        frame = np.asarray(cache.ComputeRelativeTransform(mesh, model)[0])
        vertices.append(points @ frame[:3, :3] + frame[3, :3])
    points = np.vstack(vertices)
    return points[ConvexHull(points).vertices]


def stored_vertices(pen, folder, vertices):
    """Express the full rollerball in the moving back board's frame."""
    relative = Rotation.from_quat(folder[3:]).inv()
    center = relative.apply(pen[:3] - folder[:3])
    orientation = relative * Rotation.from_quat(pen[3:])
    return center + orientation.apply(vertices)


def check_retention(points, reference, speed, contact, *, settled):
    """Bound even transient contact with the cover and sliding relative to the paper."""
    # The upper sheet spans ±127 mm by [-89, 100] mm. Its top and the
    # underside of the slip pocket delimit the clear volume with the lid shut.
    low, high = points.min(axis=0), points.max(axis=0)
    require(
        np.all(low >= [-0.127, -0.089, 0.0095 - RIGID_MM / 1000])
        and np.all(high <= [0.127, 0.100, 0.0544])
        and low[2] < 0.0105,
        "Pen outside folder",
    )
    require(contact[0] == 0, "Cover brushed the pen")
    if reference is not None:
        drift = np.linalg.norm(points - reference, axis=1)
        require(drift.max() < 0.001, "Pen shifted during closure")
    require(contact[1] > 0.05, "Pen not supported by the paper")
    if settled:
        require(speed < 0.03, "Pen not at rest")


class FolderStorePen:
    robot = "tabletop_revotron"
    actions = ("Lift Pen", "Open", "Store Pen", "Close")
    target = "object_1_insert_pen_pen"
    targets = (target, "Cover + pen", target, "cover")

    def __init__(self, sim):
        self.sim = sim
        self.previous = sim.target.copy()
        self.drive = np.empty((1, sim.ids.size), np.float32)
        self.instances = np.array([0], np.int32)
        sim.set_hand_friction(0.95, 0.85)
        self.folder = sim.view.create_articulation_view("/root/E_body_1")
        paths = ["/root/E_envelope_2", "/root/E_body_1", "/pen", "/Table"]
        self.cover, self.base, self.pen = [sim.view.create_rigid_body_view(p) for p in paths[:3]]
        objects = sim.stage.GetPrimAtPath("/World/Objects")
        model = objects.GetChild("object_0_flat_folder").GetChild("Model")
        self.models = [
            model.GetChild("E_envelope_2"),
            model.GetChild("E_body_1"),
            objects.GetChild(self.target),
        ]
        links = sorted(reporting_links(sim))
        self.left = np.array([n.startswith("left_") for n in links])
        self.pinch = [
            links.index(f"right_{finger}_DIP_Link") for finger in ("thumb", "index", "middle")
        ]
        self.contact = sim.view.create_rigid_contact_view(
            paths, [[f"{BODY}/{n}" for n in links]] * len(paths)
        )
        self.forces = np.zeros((len(paths), len(links)))
        self.hull = pen_hull(self.models[2].GetChild("Model"))
        self.reference = None
        self.support = sim.view.create_rigid_contact_view("/pen", paths[:2])

    def angle(self):
        return -float(self.folder.get_dof_positions()[0, 0])

    def position(self):
        return self.pen.get_transforms()[0, :3]

    def show(self):
        for body, model in zip((self.cover, self.base, self.pen), self.models, strict=True):
            show_pose(model, body.get_transforms()[0])

    def before_step(self):
        sim = self.sim
        part = sim.clock % 8 + 1
        # Interpolate only robot targets between the 60 Hz commands.
        self.drive[0, sim.ids] = self.previous + (sim.target - self.previous) * (part / 8)
        sim.hand.set_dof_position_targets(self.drive, self.instances)
        if part == 8:
            self.previous = sim.target.copy()
        self.forces = np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)
        if self.reference is not None:
            self.check_stored(settled=False)
        if self.forces.max() > 80 or self.forces[3].max() > 2:
            raise RuntimeError("Contact limit")

    def lift(self, sim):
        # Mirror the rollerball tripod, with a lighter squeeze for horizontal transport.
        ready = sim.home.copy()
        ready[1] = (*PICK, *OPEN)
        above = sim.shift(ready, [ZERO, [0, 0, 0.122]])
        touch = ready.copy()
        touch[1, 7:20] = TOUCH
        hold = touch.copy()
        hold[1, 9:12] += (0.048, 0.016, 0.013)
        hold[1, 13] += 0.035
        hold[1, 17] += 0.043
        yield from sim.move(above, 130, "Reaching")
        yield from sim.move(ready, 88, "Lowering")
        yield from sim.move(touch, 44, "Grasping")
        yield from sim.move(hold, 54, "Squeezing")
        yield from sim.move(hold, 22, "Holding")
        yield from sim.translate([ZERO, [0, 0, 0.122]], 115, "Lifting")
        self.check_grip()

    def check_grip(self):
        if self.position()[2] < 0.93 or self.forces[2, self.pinch].min() < 0.1:
            raise RuntimeError("Pen slipped")

    def swing(self, sim, opening):
        q = sim.target.copy()
        q[0] = EDGE
        neutral = sim.palms(q)[0, :3, :3]
        # Centre of the distal index pad in the left palm frame.
        pad = np.array([0.06329, -0.04389, 0.17844])
        if not opening:
            # The open cover slopes toward the desk. Flatten and spread the fingers
            # so only the distal index slides under the edge, clear of the desk.
            q[0, 7:] = (
                [0.28, 0.22, 0.02, 0.05, 0.00]
                + [0.085, 0.31, -0.11, -0.27]
                + [-0.052, 0.18, -0.09, -0.18]
                + [-0.14, 0.12, -0.06, -0.12]
                + [-0.225, 0.08, -0.04, -0.06]
            )
            pad = np.array([0.01661, -0.05158, 0.20603])
        low, high = sim.bounds[0, :7].T.copy()
        high[3] = -0.15

        def reach(x, y, z, angle=0):
            # Roll the forearm as the fingertip follows the free hinge.
            last = q[0, :7].copy()
            if opening:
                tilt = Rotation.from_euler("x", 0.16 * angle, degrees=True)
                roll = Rotation.from_euler("z", 15 - 0.32 * abs(angle), degrees=True)
            else:
                tilt = Rotation.from_euler("zx", [-6, 1 + 0.16 * angle], degrees=True)
                roll = Rotation.from_euler("z", 32 - 0.34 * angle, degrees=True)
            target = tilt.as_matrix() @ neutral @ roll.as_matrix()

            def error(v):
                q[0, :7] = v
                m = sim.palms(q)[0]
                tip = m[:3, :3] @ pad + m[:3, 3]
                rot = Rotation.from_matrix(m[:3, :3] @ target.T).as_rotvec()
                return np.r_[400 * (tip - [x, y, z]), rot, 0.08 * (v - last)]

            q[0, :7] = least_squares(error, last, bounds=(low, high)).x
            return q.copy()

        x = -0.15 if opening else -0.14
        if opening:
            yield from sim.move(reach(-0.195, 0.48, 0.933), 115, "Approaching")
            yield from sim.move(reach(-0.195, 0.48, 0.846), 65, "Lowering")
            yield from sim.move(reach(x, 0.48, 0.846), 55, "Under cover")
            offset, arc = [0, -0.109, -0.036], -111
        else:
            yield from sim.move(reach(-0.202, 0.631, 0.916), 96, "Reaching back")
            yield from sim.move(reach(-0.194, 0.708, 0.834), 62, "Lowering")
            yield from sim.move(reach(x, 0.708, 0.834), 65, "Under cover")
            offset, arc = [0, 0.119, -0.048], 137
        sweep = []
        for angle in np.linspace(0, arc, 11)[1:]:
            y, z = Rotation.from_euler("x", angle, degrees=True).apply(offset)[1:]
            sweep.append((18 if opening else 23, reach(x, 0.589 + y, 0.882 + z, angle)))
        for pose in joint_spline(sim.target, *sweep):
            yield sim.step(pose, "Opening" if opening else "Closing")
        if opening:
            yield from sim.move(reach(-0.206, 0.51, 0.993), 72, "Withdrawing")
            self.check_grip()
            if self.angle() < 1.745:
                raise RuntimeError("Cover not open")
        else:
            yield from sim.move(reach(-0.155, 0.485, 0.932), 65, "Following cover")
            yield from sim.move(reach(-0.203, 0.485, 0.932), 63, "Withdrawing")
            for label in sim.move(sim.target, 300, "Settling"):
                if abs(self.angle()) > 0.0873 or self.forces[:3].sum() > 0.15:
                    raise RuntimeError("Cover not released")
                self.check_stored()
                yield label

    def check_stored(self, *, settled=True):
        pose = self.pen.get_transforms()[0]
        base = self.base.get_transforms()[0]
        x, y, z = pose[:3]
        require(
            abs(x) <= 0.04 and abs(y - 0.48) <= 0.06 and 0.823 <= z <= 0.875,
            "Pen not centered on the desk",
        )
        require(self.forces[2].sum() == 0, "Hand still touching the stored pen")
        points = stored_vertices(pose, base, self.hull)
        speed = np.linalg.norm(self.pen.get_velocities()[0, :3])
        contact = np.linalg.norm(self.support.get_contact_force_matrix(STEP)[0], axis=-1)
        check_retention(points, self.reference, speed, contact, settled=settled)
        if self.reference is None:
            self.reference = points

    def store(self, sim):
        self.check_grip()
        x, y, _ = self.position()
        for label in sim.translate([ZERO, [-x, 0.479 - y, 0]], 205, "Centre pen"):
            self.check_grip()
            yield label
        yield from sim.translate([ZERO, [0, 0, -0.1115]], 115, "Lowering")
        release = sim.target.copy()
        release[1, 7:] = OPEN
        touch = sim.target.copy()
        touch[1, 7:20] = TOUCH
        # Unload the three pads before spreading them so the barrel cannot catch
        # on the rigid middle finger as it comes to rest.
        yield from sim.move(touch, 48, "Releasing")
        yield from sim.move(release, 52, "Releasing")
        self.check_stored()
        yield from sim.translate([ZERO, [0, 0, 0.123]], 120, "Withdrawing")
        yield from sim.translate([ZERO, [0.285, -0.025, 0]], 185, "Clearing folder")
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
