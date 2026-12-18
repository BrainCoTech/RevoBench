"""Right index press and switch-driven lighting and cooling for the desktop."""

import math

import numpy as np
from pxr import Gf, Usd


class Power:
    def __init__(self, sim):
        self.unit = sim.view.create_articulation_view("/PowerUnit")
        names = self.unit.shared_metatype.dof_names
        self.switch, self.fan = names.index("switch"), names.index("fan")
        self.contact = sim.view.create_rigid_contact_view(
            "/revotron_bimanual/right_index_DIP_Link", ["/PowerUnit/power_cap"]
        )
        model = sim.stage.GetPrimAtPath("/World/Objects/power_unit/Model")
        self.cap = model.GetChild("power_cap").GetAttribute("xformOp:translate")
        self.rest = self.cap.Get()
        self.rotor = model.GetChild("rotor").GetAttribute("xformOp:rotateZ")
        looks = sim.stage.GetPrimAtPath("/World/Objects/chassis/Model/Looks")
        self.lights = []
        for name, rgb in (
            ("Ice", (0.025, 0.77, 1)),
            ("Iris", (0.48, 0.11, 1)),
            ("Amber", (1, 0.32, 0.038)),
        ):
            shader = looks.GetChild(name).GetChild("PreviewSurface")
            self.lights.append((shader.GetAttribute("inputs:emissiveColor"), Gf.Vec3f(*rgb)))
        self.age = -1
        self.stable = 0
        self.travel = self.angle = self.speed = 0.0

    def update(self):
        joints = self.unit.get_dof_positions()[0]
        self.travel, self.angle = -float(joints[self.switch]), float(joints[self.fan])
        force = np.linalg.norm(self.contact.get_contact_force_matrix(1 / 480))
        # The electrical latch needs both actual switch travel and index contact.
        if self.age < 0 and not (self.travel >= 0.0034 and force > 0.15):
            return
        self.age += 1
        if self.age <= 48:
            velocity = np.zeros((1, 2), dtype=np.float32)
            velocity[0, self.fan] = 38 * self.age / 48
            self.unit.set_dof_velocity_targets(velocity, np.array([0], np.int32))
        self.speed = float(self.unit.get_dof_velocities()[0, self.fan])
        ready = self.age >= 27 and self.travel < 0.001 and force < 0.05 and self.speed > 0.85 * 38
        self.stable = self.stable + 1 if ready else 0

    def show(self):
        self.cap.Set(self.rest - Gf.Vec3d(self.travel, 0, 0))
        self.rotor.Set(math.degrees(self.angle))
        for i, (light, color) in enumerate(self.lights):
            level = min(1.0, max(0.0, (self.age / 60 - 0.1 * i) / 0.24))
            light.Set(color * (5 * level))

    def idle(self, stage, edits, elapsed):
        # After the fan has settled, only its visible rotor needs updating.
        self.angle = (self.angle + self.speed * max(0, elapsed)) % math.tau
        with Usd.EditContext(stage, edits):
            self.rotor.Set(math.degrees(self.angle))

    def run(self, sim):
        # Arm poses aim the index along the switch axis. The other fingers curl clear of the case.
        ready = sim.home.copy()
        ready[1, :7] = (1.60287, -0.92408, -1.62681, -1.53061, -0.49063, 0.48139, -0.33647)
        ready[1, 7:12] = (0.32, 0.63, 0.26, 0.37, 0.39)
        ready[1, 12:16] = (0.066, 0.615, 0.32, 0.12)
        ready[1, 16:] = (0, 1.15, 1.37, 1.12) * 3
        press = ready.copy()
        press[1, :7] = (1.31422, -0.75368, -1.19193, -1.27125, -0.94777, 0.47882, -0.4676)
        for goal, ticks, status in (
            (ready, 72, "Reaching"),
            (press, 60, "Pressing"),
            (press, 18, "Pressing"),
            (ready, 48, "Releasing"),
            (sim.home, 72, "Returning"),
        ):
            for q in sim.interpolate(goal, ticks):
                result = sim.step(q, status)
                self.update()
                yield result
        if self.age < 0:
            raise RuntimeError("Switch not pressed")
        if self.stable < 30:
            raise RuntimeError("Power unstable")
