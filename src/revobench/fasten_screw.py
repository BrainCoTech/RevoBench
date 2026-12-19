"""A thumb-operated driver with a passive screw and six-millimetre thread pitch."""

import numpy as np
from pxr import Gf
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

ONE = np.array([0], np.int32)
ZERO = [0, 0, 0]
# Right palm next to the handle. Clear the bezel before moving the thumb over the switch.
ARM = [1.722151, -1.2443642, -1.7843412, -1.6756417, -0.3477015, 0.0162191, -0.3196618]
OPEN = [0.55, 0.15, 0.05, 0.05, 0.05] + [0, 0.05, 0.05, 0.05] * 4
GRIP = [0.7382602, 1.0210782, 0.5269989, 1.553299, 1.5129569] + [0, 1.38, 1.46, 1.24] * 4
CLEAR = [0.0, 0.6798721, 0.0374841, 0.6736824, 1.761599]
HOVER = [0.0166973, 0.9568485, 0.4498785, 0.3698467, 1.761599]
PRESS = [0.006496, 0.9446982, 0.6107374, 0.8733351, 1.761599]


class FastenScrew:
    actions = ("Pick Up", "Fasten", "Dock")
    target = "electric_screwdriver"

    def __init__(self, sim):
        sim.set_hand_friction(1, 0.9)
        self.tool = sim.view.create_articulation_view("/ElectricScrewdriver/body")
        self.work = sim.view.create_articulation_view("/ScrewWorkpiece/base")
        self.stand = sim.view.create_rigid_body_view("/ScrewdriverStand")
        self.zero = self.tool.get_root_transforms()[0, :3].copy()
        self.theta = 0.0
        self.angle = 0.0
        self.motor = False
        self.sd = np.zeros((1, 2), np.float32)
        self.wp = self.sd.copy()
        tips = [BODY + "/" + n for n in sim.meta.link_names if n.startswith("right_")]
        self.thumb = ["thumb_" in p for p in tips]
        button = "/ElectricScrewdriver/power_button"
        shaft = "/ElectricScrewdriver/spindle"
        head = "/ScrewWorkpiece/screw"
        self.grip = sim.view.create_rigid_contact_view("/ElectricScrewdriver/body", tips)
        self.press = sim.view.create_rigid_contact_view(button, [p for p in tips if "thumb_" in p])
        self.hit = sim.view.create_rigid_contact_view(head, [shaft, *tips])
        self.table = sim.view.create_rigid_contact_view("/Table", tips)
        self.peaks = np.zeros(5)
        self.speed = 0.0
        objects = sim.stage.GetPrimAtPath("/World/Objects")
        self.dock_model = objects.GetChild("screwdriver_stand")
        self.links = []
        for device, name, parts in [
            (self.tool, self.target, ("body", "power_button", "spindle")),
            (self.work, "workpiece", ("screw",)),
        ]:
            obj = objects.GetChild(name)
            origin = np.array(obj.GetAttribute("xformOp:translate").Get())
            for part in parts:
                child = obj.GetChild("Model").GetChild(part)
                self.links.append(
                    (device, device.shared_metatype.link_names.index(part), child, origin)
                )
        self.led = (
            objects.GetChild(self.target)
            .GetChild("Model")
            .GetChild("body")
            .GetChild("status_led")
            .GetAttribute("primvars:displayColor")
        )

    def show(self):
        show_pose(self.dock_model, self.stand.get_transforms()[0])
        for body, i, model, origin in self.links:
            pose = body.get_link_transforms()[0, i].copy()
            pose[:3] -= origin
            show_pose(model, pose)
        color = (0.12, 0.96, 0.36) if self.motor else (0.15, 0.65, 0.95)
        self.led.Set([Gf.Vec3f(*color)])

    def before_step(self):
        depth, angle = self.work.get_dof_positions()[0]
        # Only bit contact rotates the screw. The depth joint follows measured turns.
        self.theta += (float(angle) - self.angle + np.pi) % (2 * np.pi) - np.pi
        self.angle = float(angle)
        self.wp[0, 0] = min(0, max(-0.024, self.theta * 0.006 / (2 * np.pi)))
        self.work.set_dof_position_targets(self.wp, ONE)
        press = -self.tool.get_dof_positions()[0, 0]
        self.speed = max(self.speed, abs(self.tool.get_dof_velocities()[0, 1]))
        # The switch has hysteresis and the spindle cuts out when the screw seats.
        self.motor = depth > -0.0236 and press >= (0.001 if self.motor else 0.002)
        self.sd[0, 1] = -14 if self.motor else 0.0
        self.tool.set_dof_velocity_targets(self.sd, ONE)
        h = self.forces(self.hit)
        self.peaks = np.maximum(
            self.peaks,
            [
                h[0],
                h[1:].sum(),
                self.forces(self.press).sum(),
                self.forces(self.table).sum(),
                press,
            ],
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
        return self.work.get_link_transforms()[0, 2, :3].astype(float)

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
        q[1, 7:12] = pose
        yield from sim.move(q, ticks, label)

    def pickup(self, sim):
        ready = sim.home.copy()
        ready[1] = ARM + OPEN
        palm = sim.palms(ready)[1]
        lateral, forward = palm[:3, 0], palm[:3, 2]
        self.away = -0.115 * forward - 0.015 * lateral
        self.high = sim.shift(ready, [ZERO, self.away - 0.015 * lateral + [0, 0, 0.14]])
        self.pre = sim.shift(ready, [ZERO, self.away])
        yield from sim.move(self.high, 90, "Approaching")
        yield from sim.move(self.pre, 54, "Lowering")
        yield from sim.translate([ZERO, -self.away], 65, "Reaching")
        close = sim.shift(sim.target, [ZERO, 0.006 * lateral])
        close[1, 7:] = np.clip(GRIP, *sim.bounds[1, 7:].T)
        yield from sim.move(close, 66, "Gripping")
        yield from sim.translate([ZERO, [0, 0, 0.115]], 84, "Lifting")
        yield from sim.move(sim.target, 16, "Steadying")
        if self.tool.get_root_transforms()[0, 2] - self.zero[2] < 0.075 or self.load().min() < 0.25:
            raise RuntimeError("Driver slipped")

    def fasten(self, sim):
        for h, ticks in ((0.057, 115), (0.035, 45), (0.012, 48), (0.002, 30)):
            yield from self.place(sim, self.screw() + [0, 0, h], ticks, "Aligning")
        for p, n, l in [
            (CLEAR, 27, "Clearing rim"),
            (HOVER, 27, "Positioning thumb"),
            (PRESS, 33, "Pressing switch"),
        ]:
            yield from self.button(sim, p, n, l)
        # Follow the descending head without integrating axial force against the stop.
        stable = 0
        seat = sim.palms(sim.target)[1, 2, 3]
        for i in range(390):
            tip, _ = self.tip()
            delta = self.screw() + [0, 0, -0.0005] - tip
            delta = np.clip(delta * 0.15, -0.001, 0.001)
            delta[2] = np.clip(
                seat + self.work.get_dof_positions()[0, 0] - 0.003 - sim.palms(sim.target)[1, 2, 3],
                -0.001,
                0.001,
            )
            q = sim.shift(sim.target, [ZERO, delta])
            yield sim.step(q, "Driving screw")
            stable = stable + 1 if self.work.get_dof_positions()[0, 0] < -0.0228 else 0
            if stable >= 18:
                break
        if (
            stable < 18
            or self.peaks[0] < 0.25
            or self.peaks[2] < 0.25
            or self.speed < 3
            or self.peaks[4] < 0.002
        ):
            raise RuntimeError("Driver missed switch or screw")
        for p, n, l in [
            (HOVER, 27, "Releasing switch"),
            (CLEAR, 27, "Clearing switch"),
            (OPEN[:5], 30, "Opening thumb"),
            (GRIP[:5], 30, "Gripping"),
        ]:
            yield from self.button(sim, p, n, l)
        if (
            self.theta > -3.2 * 2 * np.pi
            or self.motor
            or self.tool.get_dof_positions()[0, 0] < -0.0012
        ):
            raise RuntimeError("Screw not seated or switch stuck")

    def dock(self, sim):
        yield from self.place(sim, self.screw() + [0, 0, 0.105], 80, "Lifting")
        for dz, t in [(0.135, 110), (0.12, 40), (0.024, 90)]:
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
            delta = self.tool.get_root_transforms()[0, :3] - self.zero
            depths.append(self.work.get_dof_positions()[0, 0])
            if (
                np.linalg.norm(delta[:2]) > 0.035
                or abs(delta[2]) > 0.025
                or self.load().sum() + self.forces(self.press).sum() > 0.15
                or self.tool.get_dof_positions()[0, 0] < -0.0012
            ):
                raise RuntimeError("Driver not released in dock")
            yield label
        if np.ptp(depths) > 0.001 or max(depths) > -0.020 or self.theta > -3.2 * 2 * np.pi:
            raise RuntimeError("Screw came loose")

    def run(self, sim, index):
        held = 0
        for label in (self.pickup, self.fasten, self.dock)[index](sim):
            if self.peaks[1] >= 0.2 or self.peaks[3] >= 2:
                raise RuntimeError("Hand touched screw or table")
            if index == 0 and label == "Lifting" and self.load().min() >= 0.2:
                held += 1
            yield label
        if index == 0 and held < 30:
            raise RuntimeError("Insufficient grip")
