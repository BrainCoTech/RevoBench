"""Index-operated hex driver with a passive screw and six-millimetre lead."""

from functools import lru_cache

import numpy as np
from pxr import Gf, PhysicsSchemaTools
from scipy.spatial.transform import Rotation

from .fasten_screw_checks import HOLD_MM, ON_MM, PITCH_MM, verify_drive
from .physics import BODY, STEP, show_pose
from .tabletop.safety import reporting_links, require, verify_motion

ONE = np.array([0], np.int32)
ZERO = [0, 0, 0]
# Thumb opposes the three lower fingers. The index rests on the sprung key.
ARM = [1.722151, -1.2443642, -1.7843412, -1.6756417, -0.3477015, 0.0162191, -0.3196618]
OPEN = [0.55, 0.15, 0.05, 0.05, 0.05] + [0, 0.05, 0.05, 0.05] * 4
GRIP = (
    [1.01, 0.492, 0.414, 1.205, 0.85]  # Thumb
    + [-0.005, 0.481, 1.35, 0.1]  # Index
    + [0.002, 0.72, 1.19, 0.623]  # Middle
    + [0.004, 0.45, 1.46, 0.561]  # Ring
    + [0.006, 0.48, 1.18, 0.307]  # Little
)
PRESS = [0, 0.55, 1.39, 0.14]


@lru_cache(maxsize=256)
def decode(actor, collider):
    path = PhysicsSchemaTools.intToSdfPath(collider)
    return (
        PhysicsSchemaTools.intToSdfPath(actor).name,
        path.name,
        "_DIP_rubber_link/" in str(path),
    )


class FastenScrew:
    robot = "tabletop_revotron"
    actions = ("Pick Up", "Fasten", "Dock")
    target = "electric_screwdriver"

    def __init__(self, sim):
        sim.set_hand_friction(0.95, 0.85)
        self.sim = sim
        self.robot_links = reporting_links(sim)
        self.elbows = [sim.meta.link_names.index(n) for n in ("Link4_L", "Link4_R")]
        self.max_elbow = 0.0
        self.pair_depth = {}
        self.samples = []
        self.prev = sim.target.copy()
        self.drive = np.empty((1, 56), np.float32)
        self.tool = sim.view.create_articulation_view("/ElectricScrewdriver/body")
        self.work = sim.view.create_articulation_view("/ScrewWorkpiece/base")
        self.stand = sim.view.create_rigid_body_view("/ScrewdriverStand")
        self.zero = self.tool.get_root_transforms()[0, :3].copy()
        self.theta = 0.0
        self.angle = 0.0
        self.motor = False
        self.seated = False
        self.tool_rates = np.zeros((1, 2), np.float32)
        self.work_positions = self.tool_rates.copy()
        tips = [BODY + "/" + n for n in sim.meta.link_names if n.startswith("right_")]
        self.thumb = ["thumb_" in p for p in tips]
        button = "/ElectricScrewdriver/power_button"
        self.grip = sim.view.create_rigid_contact_view("/ElectricScrewdriver/body", tips)
        self.press = sim.view.create_rigid_contact_view(button, [p for p in tips if "index_" in p])
        self.screw_id = self.work.shared_metatype.link_names.index("screw")
        self.spindle_id = self.tool.shared_metatype.link_names.index("spindle")
        objects = sim.stage.GetPrimAtPath("/World/Objects")
        self.dock_model = objects.GetChild("screwdriver_stand")
        self.links = []
        for device, name, parts in [
            (self.tool, self.target, ("body", "power_button", "spindle")),
            (self.work, "workpiece", ("base", "carriage", "screw")),
        ]:
            obj = objects.GetChild(name)
            origin = np.array(obj.GetAttribute("xformOp:translate").Get())
            for part in parts:
                child = obj.GetChild("Model").GetChild(part)
                self.links.append(
                    (device, device.shared_metatype.link_names.index(part), child, origin)
                )
        self.led = sim.stage.GetPrimAtPath("/World/Looks/lamp/Surface").GetAttribute(
            "inputs:emissiveColor"
        )

    def show(self):
        show_pose(self.dock_model, self.stand.get_transforms()[0])
        for body, i, model, origin in self.links:
            pose = body.get_link_transforms()[0, i].copy()
            pose[:3] -= origin
            show_pose(model, pose)
        color = (0.08, 0.83, 0.24) if self.motor else (0.01, 0.42, 0.58)
        self.led.Set(Gf.Vec3f(*color))

    def before_step(self):
        part = self.sim.clock % 8 + 1
        if part > 1:
            self.sample()
        self.drive[0, self.sim.ids] = self.prev + (self.sim.target - self.prev) * (part / 8)
        self.sim.hand.set_dof_position_targets(self.drive, ONE)
        if part == 8:
            self.prev = self.sim.target.copy()
        depth, angle = self.work.get_dof_positions()[0]
        # Only bit contact rotates the screw. The depth joint follows measured turns.
        self.theta += (float(angle) - self.angle + np.pi) % (2 * np.pi) - np.pi
        self.angle = float(angle)
        self.work_positions[0, 0] = min(0, max(-0.024, self.theta * PITCH_MM / (2000 * np.pi)))
        self.work.set_dof_position_targets(self.work_positions, ONE)
        stroke = -1000 * self.tool.get_dof_positions()[0, 0]
        # The depth stop latches the clutch until the next screw.
        if depth <= -0.02395:
            self.seated = True
        self.motor = not self.seated and stroke >= (HOLD_MM if self.motor else ON_MM)
        self.tool_rates[0, 1] = -14 if self.motor else 0.0
        self.tool.set_dof_velocity_targets(self.tool_rates, ONE)

    def sample(self):
        # The first seven fetches are read in before_step, the eighth in run.
        sim = self.sim
        require(sim.clock == len(self.samples) + 1, "Missing PhysX substep")
        q = sim.hand.get_dof_positions()[0, sim.ids]
        low, high = sim.bounds.transpose(2, 0, 1)
        require(np.all((low <= q) & (q <= high)), "Robot joint limit")
        margin = np.minimum(q - low, high - q)
        require(margin[:, 4:7].min() > 0.05, "Wrist near joint limit")
        height = sim.hand.get_link_transforms()[0, self.elbows, 2].max()
        self.max_elbow = max(self.max_elbow, float(height))
        finger = flank = 0.0
        heads, points = sim.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, ca, soft_a = decode(h.actor0, h.collider0)
            b, cb, soft_b = decode(h.actor1, h.collider1)
            pair = (a, b, "soft" if soft_a or soft_b else "rigid")
            for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = points[j]
                force = abs(sum(c.impulse[k] * c.normal[k] for k in range(3))) / STEP
                depth = -1000 * c.separation
                if force < 1e-6 and depth <= 0:
                    continue
                self.pair_depth[pair] = max(self.pair_depth.get(pair, 0.0), depth)
                if "screw" in (a, b) and (a in self.robot_links or b in self.robot_links):
                    raise RuntimeError("Hand touched screw")
                if {a, b} == {"right_index_DIP_Link", "power_button"} and "key" in (ca, cb):
                    finger += force
                # Opposite socket walls can transmit torque with zero net force.
                if (
                    {a, b} == {"spindle", "screw"}
                    and "hex_bit" in (ca, cb)
                    and (ca.startswith("socket_") or cb.startswith("socket_"))
                ):
                    flank += force
        stroke, spin = self.tool.get_dof_positions()[0]
        depth, angle = self.work.get_dof_positions()[0]
        speed = self.tool.get_dof_velocities()[0, 1]
        bit = self.tool.get_link_transforms()[0, self.spindle_id]
        head = self.work.get_link_transforms()[0, self.screw_id]
        tip = bit[:3] - Rotation.from_quat(bit[3:]).apply([0, 0, 0.054])
        rel = Rotation.from_quat(head[3:]).inv().apply(tip - head[:3]) * 1000
        self.samples.append(
            (
                sim.clock,
                self.motor,
                -1000 * stroke,
                finger,
                flank,
                speed,
                spin,
                angle,
                -1000 * depth,
                12 - rel[2],
                np.linalg.norm(rel[:2]),
            )
        )

    def forces(self, contact):
        return np.linalg.norm(contact.get_contact_force_matrix(STEP)[0], axis=-1)

    def load(self):
        f = self.forces(self.grip)
        return np.array([f[self.thumb].sum(), f[np.logical_not(self.thumb)].sum()])

    def tip(self):
        p = self.tool.get_root_transforms()[0]
        axis = Rotation.from_quat(p[3:]).apply([0, 0, 1])
        return p[:3] - 0.054 * axis, axis

    def screw(self):
        return self.work.get_link_transforms()[0, self.screw_id, :3].astype(float)

    def place(self, sim, goal, ticks, label):
        tip, axis = self.tip()
        rot = Rotation.align_vectors([[0, 0, 1]], axis[None])[0]
        hand = sim.palms(sim.target)[1, :3, 3]
        delta = goal - tip + rot.apply(hand - tip) - (hand - tip)
        q = sim.shift(sim.target, [ZERO, delta], [ZERO, rot.as_rotvec()])
        yield from sim.move(q, ticks, label)
        yield from sim.move(q, 12, label)

    def button(self, sim, pose, ticks, label):
        q = sim.target.copy()
        q[1, 12:16] = pose
        yield from sim.move(q, ticks, label)

    def pickup(self, sim):
        ready = sim.home.copy()
        ready[1] = ARM + OPEN
        palm = sim.palms(ready)[1]
        lateral, forward = palm[:3, 0], palm[:3, 2]
        ready = sim.shift(ready, [ZERO, -0.009 * forward - 0.031 * lateral])
        self.away = -0.115 * forward - 0.015 * lateral
        self.high = sim.shift(ready, [ZERO, self.away - 0.015 * lateral + [0, 0, 0.14]])
        self.pre = sim.shift(ready, [ZERO, self.away])
        yield from sim.move(self.high, 90, "Approaching")
        yield from sim.move(self.pre, 54, "Lowering")
        yield from sim.translate([ZERO, -self.away], 65, "Reaching")
        close = sim.target.copy()
        close[1, 7:] = GRIP
        yield from sim.move(close, 84, "Gripping")
        yield from sim.translate([ZERO, [0, 0, 0.115]], 84, "Lifting")
        yield from sim.move(sim.target, 16, "Steadying")
        if self.tool.get_root_transforms()[0, 2] - self.zero[2] < 0.075 or self.load().min() < 0.25:
            raise RuntimeError("Driver slipped")

    def fasten(self, sim):
        for h, ticks in ((0.057, 115), (0.035, 45), (0.012, 48), (0.004, 30)):
            yield from self.place(sim, self.screw() + [0, 0, h], ticks, "Aligning")
        yield from self.button(sim, PRESS, 35, "Pressing switch")
        # Follow the descending head without integrating axial force against the stop.
        stable = 0
        seat = sim.palms(sim.target)[1, 2, 3]
        for _ in range(390):
            tip, _ = self.tip()
            delta = self.screw() + [0, 0, -0.0005] - tip
            delta = np.clip(delta * 0.15, -0.001, 0.001)
            delta[2] = np.clip(
                seat + self.work.get_dof_positions()[0, 0] - 0.001 - sim.palms(sim.target)[1, 2, 3],
                -0.001,
                0.001,
            )
            q = sim.shift(sim.target, [ZERO, delta])
            yield sim.step(q, "Driving screw")
            stable = stable + 1 if self.work.get_dof_positions()[0, 0] < -0.0228 else 0
            if stable >= 18:
                break
        require(stable >= 18 and self.seated, "Screw did not seat")
        yield from self.button(sim, GRIP[5:9], 35, "Releasing switch")
        self.result = verify_drive(self.samples)

    def dock(self, sim):
        yield from self.place(sim, self.screw() + [0, 0, 0.105], 80, "Lifting")
        for dz, t in [(0.135, 110), (0.12, 40), (0.0205, 90)]:
            yield from self.place(
                sim, self.stand.get_transforms()[0, :3] + [0, 0, dz], t, "Returning"
            )
        q = sim.target.copy()
        q[1, 7:] = OPEN
        yield from sim.move(q, 60, "Releasing")
        yield from sim.translate([ZERO, self.away], 65, "Withdrawing")
        yield from sim.move(self.high, 60, "Clearing")
        yield from sim.move(sim.home, 110, "Returning home")
        depths = []
        for label in sim.move(sim.home, 25, "Checking"):
            tip, axis = self.tip()
            delta = tip - self.stand.get_transforms()[0, :3]
            depths.append(self.work.get_dof_positions()[0, 0])
            if (
                np.linalg.norm(delta[:2]) > 0.003
                or abs(delta[2] - 0.020) > 0.002
                or axis[2] < 0.999
                or self.load().sum() + self.forces(self.press).sum() > 0.15
                or self.tool.get_dof_positions()[0, 0] < -0.0012
            ):
                raise RuntimeError("Driver not released in dock")
            yield label
        if np.ptp(depths) > 0.001 or max(depths) > -0.023 or self.theta > -3.85 * 2 * np.pi:
            raise RuntimeError("Screw came loose")

    def run(self, sim, index):
        held = 0
        for label in (self.pickup, self.fasten, self.dock)[index](sim):
            self.sample()
            if index == 0 and label == "Lifting" and self.load().min() >= 0.2:
                held += 1
            yield label
        if index == 0 and held < 30:
            raise RuntimeError("Insufficient grip")
        self.safety = verify_motion(
            self.max_elbow, self.pair_depth, self.robot_links, worktops=("Table",)
        )
        if index == 2:
            self.result = verify_drive(self.samples)
