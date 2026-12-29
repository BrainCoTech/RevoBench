"""Contact-driven skills for the free pot lid, sliding kettle lid and stapler hinge."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from pxr import Gf
from scipy.spatial.transform import Rotation


class Pinch:
    """Approach with the right hand and keep the passive joint under finger control."""

    fingers = ("thumb", "index")

    def __init__(self, sim):
        path = "/" + self.target
        self.unit = sim.view.create_articulation_view(path + "/root_joint")
        self.model = sim.stage.GetPrimAtPath("/World/Objects" + path + "/Model")
        self.tips = sim.view.create_rigid_contact_view(
            [f"/revotron_bimanual/right_{finger}_DIP_Link" for finger in self.fingers],
            [[path + "/" + self.link]] * len(self.fingers),
        )
        self.open = sim.home.copy()
        self.open[1] = [*self.arm, *self.spread, *([0, 1.3, 1.3, 0.9] * (5 - len(self.fingers)))]
        self.hover = sim.shift(self.open, np.array([[0, 0, 0], [0, 0, 0.08]]))

    def force(self):
        return np.linalg.norm(self.tips.get_contact_force_matrix(1 / 480), axis=-1).ravel()

    def run(self, sim, index):
        if index == 0:
            yield from sim.move(self.hover, 135, "Approaching")
            yield from sim.move(self.open, 72, "Lowering hand")
            grasp = self.open.copy()
            grasp[1, 7 : 7 + len(self.pinch)] = self.pinch
            for q in sim.interpolate(grasp, 60):
                yield sim.step(q, "Grasping")
                if self.force().min() >= self.min_force:
                    break
            else:
                raise RuntimeError("Grip missed")
            yield from self.follow(sim, True)
            if not self.opened() or self.force().sum() <= 0.2:
                raise RuntimeError("Grip slipped")
        else:
            yield from self.follow(sim, False)
            yield from sim.move(self.open, 48, "Releasing")
            yield from sim.move(self.hover, 64, "Withdrawing")
            yield from sim.move(sim.home, 135, "Returning home")
            for _ in range(60):
                yield sim.step(sim.home, "Checking release")
                if not self.closed() or self.force().sum() >= 0.1:
                    raise RuntimeError("Incomplete release")


from .kettle_lid import Kettle


class Pot:
    """Pick up a loose lid by its handle and set it down under gravity."""

    target = "pot"
    actions = ("Lift Lid", "Lower Lid")
    spread = (
        0,
        0.98374,
        1.325,
        0.45,
        0.86,
        0.19215,
        0.13275,
        0.84872,
        1.09347,
        0.23992,
        0.17555,
        0.83249,
        1.0949,
    )
    pinch = (
        0,
        0.98374,
        1.21,
        0.165,
        0.61,
        0.19215,
        0.13275,
        1.20372,
        1.09347,
        0.23992,
        0.17555,
        1.18749,
        1.0949,
    )
    arm = (0.82803345, -1.15504482, -0.68922161, -1.14677563, 0.81971331, -0.39961081, 0.09912374)

    def __init__(self, sim):
        from .physics import BODY, STEP

        self.step = STEP

        self.lid = sim.view.create_rigid_body_view("/pot/link_0")
        self.base = sim.view.create_rigid_body_view("/pot/base")
        self.start = self.base.get_transforms()[0].astype(float)
        self.model = sim.stage.GetPrimAtPath("/World/Objects/pot/Model")
        fingers = [f"{BODY}/right_{f}_DIP_Link" for f in ("thumb", "index", "middle")]
        self.tips = sim.view.create_rigid_contact_view(fingers, [["/pot/link_0"]] * 3)
        self.support = sim.view.create_rigid_contact_view("/pot/link_0", ["/pot/base", "/Table"])
        self.hand = sim.view.create_rigid_contact_view(
            "/pot/link_0", [f"{BODY}/{link}" for link in sim.meta.link_names]
        )
        self.open = sim.home.copy()
        self.open[1] = [*self.arm, *self.spread, *([0, 1.3, 1.3, 0.9] * 2)]

    def before_step(self):
        p = self.base.get_transforms()[0]
        if np.linalg.norm(p[:3] - self.start[:3]) > 0.0005 or abs(p[6]) < 0.99999:
            raise RuntimeError("Pot disturbed")

    def force(self):
        return np.linalg.norm(self.tips.get_contact_force_matrix(self.step), axis=-1).ravel()

    def pose(self):
        return self.lid.get_transforms()[0].astype(float)

    def regrasp(self, sim):
        # Reconstruct the grasp from the handle's actual resting position and yaw.
        pose = self.pose()
        yaw = Rotation.from_quat(pose[3:]).as_euler("xyz")[2] + np.radians(20)
        turn = Rotation.from_rotvec([0, 0, yaw])
        nominal = sim.palms(self.open)[1]
        palm = sim.palms(sim.target)[1]
        offset = nominal[:3, 3] - [0, 0.6, 0.9488]
        delta = pose[:3] + turn.apply(offset) - palm[:3, 3]
        rot = turn * Rotation.from_matrix(nominal[:3, :3] @ palm[:3, :3].T)
        return sim.shift(sim.target, [[0, 0, 0], delta], [[0, 0, 0], rot.as_rotvec()])

    def place(self, sim, goal):
        # Correct for compliance in the grasp before the last few millimetres.
        for height, ticks in ((0.024, 88), (0.003, 40), (0.0, 22)):
            p = self.pose()
            up = Rotation.from_quat(p[3:]).apply([0, 0, 1])
            turn = Rotation.align_vectors([0, 0, 1], up)[0]
            palm = sim.palms(sim.target)[1, :3, 3]
            delta = goal + [0, 0, height] + turn.apply(palm - p[:3]) - palm
            q = sim.shift(sim.target, [[0, 0, 0], delta], [[0, 0, 0], turn.as_rotvec()])
            yield from sim.move(q, ticks, "Lower lid")

    def run(self, sim, index):
        table = np.array([0.275, 0.495, 0.8225])
        rim = self.base.get_transforms()[0, :3] + [0, 0, 0.12631]
        goal = table if index == 0 else rim
        if index == 0:
            hover = sim.shift(self.open, [[0, 0, 0], [0, 0, 0.1]])
            yield from sim.move(hover, 128, "Approach")
            approach = self.open
        else:
            approach = self.regrasp(sim)
        yield from sim.move(approach, 72, "Reach handle")
        grasp = approach.copy()
        grasp[1, 7:20] = self.pinch
        yield from sim.move(grasp, 55, "Grip")
        yield from sim.move(grasp, 12, "Steady")
        if self.force().min() < 1.95:
            raise RuntimeError("Lid handle not secured")
        height = 1.044 - self.pose()[2]
        yield from sim.translate([[0, 0, 0], [0, 0, height]], 78 if index == 0 else 112, "Lift")
        delta = goal - self.pose()[:3]
        delta[2] = 0
        for label in sim.translate([[0, 0, 0], delta], 128, "Transfer"):
            if self.pose()[2] < rim[2] + 0.045 or self.force().min() < 0.2:
                raise RuntimeError("Lid slipped during transfer")
            yield label
        yield from self.place(sim, goal)
        release = sim.target.copy()
        release[1, 7:] = self.open[1, 7:]
        # Sleeping PhysX bodies stop reporting forces. Observe weight transfer
        # at release, then verify the unsupported hand stays clear.
        supported = False
        for label in sim.move(release, 48, "Release"):
            load = self.support.get_contact_force_matrix(self.step)[0, 1 - index, 2]
            if load > 4 and not self.hand.get_contact_force_matrix(self.step).any():
                supported = True
            yield label
        if not supported:
            raise RuntimeError("Lid did not settle on the intended surface")
        yield from sim.translate([[0, 0, 0], [0, 0, 0.09]], 60, "Withdraw")
        if index == 1:
            yield from sim.move(sim.home, 128, "Home")
        for label in sim.move(sim.target, 48, "Check rest"):
            p = self.pose()
            if (
                np.linalg.norm(p[:2] - goal[:2]) > 0.003
                or abs(p[2] - goal[2]) > 0.0005
                or Rotation.from_quat(p[3:]).as_matrix()[2, 2] < 0.99995
                or np.linalg.norm(self.lid.get_velocities()) > 0.005
                or self.hand.get_contact_force_matrix(self.step).any()
            ):
                raise RuntimeError("Lid not level and at rest")
            yield label

    def show(self):
        for key, body in (("link_0", self.lid), ("base", self.base)):
            pose = body.get_transforms()[0].astype(float)
            local = (pose[:3] - [0, 0.6, 0.8225]) / 0.2
            part = self.model.GetChild(key)
            part.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*local))
            part.GetAttribute("xformOp:orient").Set(Gf.Quatd(pose[6], *pose[3:6]))


@lru_cache(maxsize=1024)
def _stapler_contact(actor, collider):
    from pxr import PhysicsSchemaTools

    path = PhysicsSchemaTools.intToSdfPath(collider)
    return (
        PhysicsSchemaTools.intToSdfPath(actor).name,
        path.name,
        "_DIP_rubber_link/" in str(path),
    )


class Stapler:
    """Brace the floating base, refill the open magazine and close the passive lid."""

    robot = "tabletop_revotron"
    actions = ("Open", "Load Strip", "Close")
    target = "stapler"
    base, magazine, lid = "E_body_2", "E_stapler_needle_3", "E_shell_1"
    zero = (0, 0, 0)
    pivot = np.array([-0.061, 0, 0.035])
    # Arm, thumb, index and middle in joint_names order (radians). The last two
    # fingers stay flexed clear of the desk throughout each three-point grip.
    curled = (-0.12, 1.08, 1.29, 0.95, -0.18, 1.0, 1.24, 0.85)
    brace_pose = (
        1.03367244, -1.82911704, -1.36501266, -1.01919666, 1.65395488, 0.28290904, -0.49598031,
        1.5484161, 1.4246753, 0.13197835, 0.01420534, 0.81327555,
        -0.05048153, 1.13260714, 0.3124683, 0.26119714,
        -0.09685673, 1.15050143, 0.64290096, -0.09895147,
    )
    brace_grip = (
        1.54928671, 1.42469136, 0.19360974, 0.05120829, 0.81066566,
        -0.03204686, 1.31988496, 0.14271329, 0.16477854,
        -0.11309045, 1.3418372, 0.4172117, -0.11068361,
    )
    cover_pose = (
        1.02505048, -1.83841974, -1.35782689, -1.05077413, 1.66898933, 0.29162752, -0.5384546,
        1.54806043, 1.42457024, 0.09535297, 0.00803652, 0.82897749,
        -0.04642357, 1.12704144, 0.33012963, 0.26450197,
        -0.09026847, 1.14767965, 0.65343828, -0.09472732,
    )
    cover_grip = (
        1.54898675, 1.42472515, 0.17502378, 0.06167154, 0.83192001,
        -0.02242149, 1.35791571, 0.11638302, 0.14402593,
        -0.11250199, 1.40361769, 0.34180081, -0.1063606,
    )
    strip_pose = (
        1.52187554, -1.84757861, -1.24587611, -1.55759787, 1.82281721, 0.31646024, -0.60103785,
        1.56096141, 1.41372237, 0.24433696, 0.65142745, 0.44667738,
        -0.05822719, 0.91084622, 0.24749229, 0.98306205,
        -0.10107162, 0.82714454, 0.77672628, 0.54876758,
    )
    strip_grip = (
        1.56044447, 1.41494561, 0.38950758, 0.58381703, 0.3654292,
        -0.05158307, 1.00998746, 0.23417058, 0.9097161,
        -0.11949195, 0.94429436, 0.72680255, 0.48247954,
    )

    def __init__(self, sim):
        from .physics import STEP
        from .tabletop.safety import reporting_links, require

        self.sim = sim
        self.robot_links = reporting_links(sim)
        require(len(self.robot_links) == 66 and STEP == 1 / 480, "Incomplete contact audit")
        self.elbows = [sim.meta.link_names.index("Link4_" + side) for side in "LR"]
        self.unit = sim.view.create_articulation_view("/stapler/" + self.base)
        self.strip = sim.view.create_rigid_body_view("/staple_strip")
        meta = self.unit.shared_metatype
        self.hinge = meta.dof_names.index("RevoluteJoint_stapler_1_up")
        model = sim.stage.GetPrimAtPath("/World/Objects/stapler/Model")
        self.links = {
            meta.link_names.index(name): model.GetChild(name).GetAttribute("xformOp:transform")
            for name in (self.base, self.magazine, self.lid)
        }
        self.origin = np.array(model.GetParent().GetAttribute("xformOp:translate").Get())
        self.refill = sim.stage.GetPrimAtPath("/World/staple_strip")
        self.rail = meta.link_names.index(self.magazine)
        self.previous = sim.home.copy()
        self.drive = np.empty((1, 56), np.float32)
        self.instance = np.zeros(1, np.int32)
        self.depths = defaultdict(float)
        self.max_elbow = 0.0
        self.result = None

    def show(self):
        from .physics import matrices, show_pose

        poses = self.unit.get_link_transforms()[0]
        local = matrices(poses)
        local[:, :3, 3] -= self.origin
        for index, attr in self.links.items():
            attr.Set(Gf.Matrix4d(local[index].T.tolist()))
        show_pose(self.refill, self.strip.get_transforms()[0])

    def angle(self):
        return -float(self.unit.get_dof_positions()[0, self.hinge])

    def poses(self):
        return (
            self.unit.get_link_transforms()[0, self.rail].astype(float),
            self.strip.get_transforms()[0].astype(float),
        )

    @staticmethod
    def fit(rail, strip):
        """Remaining end, side and floor clearances in the magazine frame, in mm."""
        frame = Rotation.from_quat(rail[3:]).inv()
        origin = frame.apply(strip[:3] - rail[:3]) * 1000
        axes = (frame * Rotation.from_quat(strip[3:])).as_matrix()
        # Project the full envelope, including yaw over both ends of the 60 mm strip.
        center = origin + axes[:, 2] * 3.8
        extent = abs(axes) @ [30, 6.4, 3.8]
        floor_error = abs(origin[2] - 21.8) + abs(axes[2, :2]) @ [30, 6.4]
        return {
            "strip_center_mm": origin.tolist(),
            "end_margin_mm": float(32.8 - abs(center[0] - 31.2) - extent[0]),
            "side_margin_mm": float(7 - abs(center[1]) - extent[1]),
            "floor_error_mm": float(floor_error),
            "upright": float(axes[2, 2]),
        }

    @classmethod
    def verify_seat(cls, rail, strip, support, hand_force):
        """The magazine floor must support the entire released strip."""
        fit = cls.fit(rail, strip)
        if not (
            fit["upright"] > 0.9999
            and min(fit["end_margin_mm"], fit["side_margin_mm"]) >= 0
            and fit["floor_error_mm"] < 0.15
            and 0.10 < support < 0.21
            and 0 <= hand_force < 0.001
        ):
            raise RuntimeError("Strip not resting on the magazine floor")
        return fit

    @classmethod
    def verify_refill(cls, rail, strip, angle, support, hand_force):
        if not abs(angle) <= np.deg2rad(1):
            raise RuntimeError("Cover did not close")
        return cls.verify_seat(rail, strip, support, hand_force)

    def before_step(self):
        # The controller sends 60 Hz targets. Only the robot drives are interpolated.
        sim = self.sim
        part = sim.clock % 8
        if part:
            self.sample()
        else:
            self.start = self.previous
            self.previous = sim.target.copy()
            self.loads = defaultdict(float)
            self.support = 0.0
        q = self.start + (self.previous - self.start) * ((part + 1) / 8)
        self.drive[0, sim.ids] = q
        sim.hand.set_dof_position_targets(self.drive, self.instance)

    def sample(self):
        """Collect compressive impulses and actual overlaps at every PhysX substep."""
        links = self.sim.hand.get_link_transforms()[0]
        self.max_elbow = max(self.max_elbow, float(links[self.elbows, 2].max()))
        heads, data = self.sim.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, ca, pad_a = _stapler_contact(h.actor0, h.collider0)
            b, cb, pad_b = _stapler_contact(h.actor1, h.collider1)
            kind = "soft" if pad_a or pad_b else "rigid"
            if b in self.robot_links or (b == "staple_strip" and a not in self.robot_links):
                a, b, ca, cb = b, a, cb, ca
            for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = data[i]
                force = abs(sum(c.impulse[j] * c.normal[j] for j in range(3))) * 480
                depth = -1000 * c.separation
                if force < 1e-6 and depth <= 0:
                    continue
                pair = (a, b, kind)
                self.depths[pair] = max(self.depths[pair], depth)
                if a in self.robot_links:
                    self.loads[a, b] += force / 8
                if a == "staple_strip" and b == self.magazine and cb == "floor":
                    self.support += force / 8

    def check_grip(self, side, body):
        forces = [
            self.loads.get((f"{side}_{digit}_DIP_Link", body), 0.0)
            for digit in ("thumb", "index", "middle")
        ]
        if min(forces[0], forces[1] + forces[2]) < 0.05:
            raise RuntimeError(f"Lost opposing contacts on {body}")

    @staticmethod
    def ease(t):
        t = np.clip(t, 0, 1)
        return t**3 * (10 + t * (6 * t - 15))

    @staticmethod
    def arc(degrees):
        return Rotation.from_euler("y", -degrees, degrees=True).apply([0.102, 0, 0.007])

    def open_cover(self, sim):
        ready = np.array([self.brace_pose + self.curled, self.cover_pose + self.curled])
        grip = ready.copy()
        grip[:, 7:20] = self.brace_grip, self.cover_grip
        hover = sim.shift(ready, [[0, 0, 0.103]] * 2)
        yield from sim.move(hover, 108, "Reach")
        yield from sim.move(ready, 60, "Straddle hinge and lid")
        yield from sim.move(ready, 8, "Settle")
        yield from sim.move(grip, 36, "Brace")
        yield from sim.move(grip, 15, "Grip lid")
        self.check_grip("left", self.base)
        self.check_grip("right", self.lid)

        # Lift with the right wrist level. Release the left fingertips at the
        # heel before the rising nose sweeps across their path.
        previous = self.arc(0)
        for k in range(1, 151):
            point = self.arc(101 * self.ease(k / 150))
            q = sim.shift(sim.target, [self.zero, point - previous])
            q[0] = grip[0] + (ready[0] - grip[0]) * self.ease((k - 30) / 17)
            q[0] += (hover[0] - ready[0]) * self.ease((k - 47) / 38)
            q[0] += (sim.home[0] - hover[0]) * self.ease((k - 49) / 80)
            yield sim.step(q, "Lift cover")
            previous = point

        release = sim.target.copy()
        release[1, 7:] = ready[1, 7:]
        yield from sim.move(release, 24, "Release lid")
        yield from sim.move(release, 26, "Check opening")
        yield from sim.translate([self.zero, [0.119, 0, 0.022]], 54, "Clear lid")

    def pick(self, sim):
        ready = sim.home.copy()
        ready[1] = self.strip_pose + self.curled
        hover = sim.shift(ready, [self.zero, [0, 0, 0.09]])
        yield from sim.move(hover, 80, "Reach refill")

        # This reference locates the grasp in the calibration pose. The free
        # strip drifts on the desk while the cover is opened, including in yaw.
        _, strip = self.poses()
        yaw = Rotation.from_quat(strip[3:]).as_euler("xyz")[2]
        turn = Rotation.from_euler("z", yaw)
        wrist = sim.palms(ready)[1, :3, 3]
        offset = wrist - [0.042, 0.493, 0.8225]
        delta = strip[:3] + turn.apply(offset) - wrist
        ready = sim.shift(ready, [self.zero, delta], [self.zero, turn.as_rotvec()])
        ready = sim.shift(ready, [self.zero, [0, 0, 0.0035]])
        yield from sim.move(ready, 54, "Lower hand")
        yield from sim.move(ready, 12, "Settle")
        grip = sim.shift(ready, [self.zero, [0, 0, -0.00352]])
        grip[1, 7:20] = self.strip_grip
        yield from sim.move(grip, 38, "Pinch strip")
        yield from sim.move(grip, 12, "Secure strip")
        self.check_grip("right", "staple_strip")
        yield from sim.translate([self.zero, [0, 0, 0.064]], 49, "Lift strip")
        if self.poses()[1][2] - strip[2] < 0.05:
            raise RuntimeError("Strip did not lift clear of the desk")
        yield from sim.translate([self.zero, [-0.0066, 0.105, 0]], 63, "Carry strip")
        yield from sim.move(sim.target, 17, "Steady strip")
        self.check_grip("right", "staple_strip")

    def load(self, sim):
        yield from self.pick(sim)
        # Correct all six pose errors about the measured strip origin. The
        # wall tops stand 30.35 mm above the base. Keep the pads above them
        # and let the staples settle between the walls under their own weight.
        for height, ticks in ((0.041, 31), (0.03175, 27), (0.03145, 13)):
            rail, strip = self.poses()
            frame = Rotation.from_quat(rail[3:])
            target = rail[:3] + frame.apply([0.0312, 0, height])
            turn = frame * Rotation.from_quat(strip[3:]).inv()
            wrist = sim.palms(sim.target)[1, :3, 3]
            delta = target + turn.apply(wrist - strip[:3]) - wrist
            q = sim.shift(sim.target, [self.zero, delta], [self.zero, turn.as_rotvec()])
            yield from sim.move(q, ticks, "Align over channel")
            yield from sim.move(q, 13, "Check alignment")
            self.check_grip("right", "staple_strip")
        fit = self.fit(*self.poses())
        if min(fit["side_margin_mm"], fit["end_margin_mm"]) < 0 or not (
            30.35 < fit["strip_center_mm"][2] < 32.5 and fit["upright"] > 0.9999
        ):
            raise RuntimeError("Strip outside loading bay")
        release = sim.target.copy()
        release[1, 7:20] = self.strip_pose[7:]
        yield from sim.move(release, 22, "Seat strip")
        yield from sim.move(release, 12, "Allow to settle")
        yield from sim.translate([self.zero, [0, 0, 0.098]], 45, "Withdraw fingers")

    def close_cover(self, sim):
        # Approach the open lid from the hinge side while the right arm clears.
        angle = np.rad2deg(self.angle())
        previous = self.arc(angle)
        q = sim.home.copy()
        q[0] = self.brace_pose + self.curled
        delta = self.pivot + previous - [-0.054, 0, 0.0255]
        ready = sim.shift(q, [delta, self.zero])
        hover = sim.shift(ready, [[0, 0, 0.078], self.zero])
        yield from sim.move(hover, 92, "Reach open lid")
        yield from sim.move(ready, 52, "Lower left hand")
        grip = ready.copy()
        grip[0, 7:20] = self.brace_grip
        yield from sim.move(grip, 28, "Grip lid")
        yield from sim.move(grip, 12, "Steady lid")
        for k in range(1, 171):
            point = self.arc(angle * (1 - self.ease(k / 170)))
            q = sim.shift(sim.target, [point - previous, self.zero])
            yield sim.step(q, "Lower cover")
            previous = point
        self.check_grip("left", self.lid)
        release = sim.target.copy()
        release[0, 7:] = ready[0, 7:]
        yield from sim.move(release, 27, "Release lid")
        yield from sim.translate([[0, 0, 0.075], self.zero], 47, "Clear lid")
        yield from sim.move(sim.home, 100, "Return home")

    def run(self, sim, index):
        from .tabletop.safety import require, verify_motion

        move = (self.open_cover, self.load, self.close_cover)[index]
        for label in move(sim):
            # The first seven contact reports are consumed by before_step.
            self.sample()
            yield label
        if index == 2:
            for label in sim.move(sim.home, 48, "Check retention"):
                self.sample()
                seat = self.verify_refill(
                    *self.poses(), self.angle(), self.support, sum(self.loads.values())
                )
                yield label

        motion = verify_motion(self.max_elbow, self.depths, self.robot_links, worktops=("Table",))
        if index == 0:
            self.open_angle = np.rad2deg(self.angle())
            require(self.open_angle >= 95 and not self.loads, "Cover did not stay open hands-free")
        elif index == 1:
            require(self.angle() >= np.deg2rad(95), "Cover fell during loading")
            self.verify_seat(*self.poses(), self.support, sum(self.loads.values()))
        else:
            self.result = {
                **seat,
                **motion,
                "open_deg": float(self.open_angle),
                "closed_deg": float(np.rad2deg(self.angle())),
                "support_n": self.support,
            }
