"""Substep safety and joint interpolation for the two pipette skills."""

import numpy as np


class LabMotion:
    def __init__(self, sim):
        from .tabletop.safety import reporting_links

        self.sim = sim
        self.links = reporting_links(sim)
        self.elbows = [sim.meta.link_names.index(n) for n in ("Link4_L", "Link4_R")]
        self.previous = sim.home.copy()
        self.command = np.empty((1, 56), np.float32)
        self.instance = np.zeros(1, np.int32)
        self.shapes = {}
        self.depth = {}
        self.elbow = 0.0
        sim.set_hand_friction(0.95, 0.85)

    def shape(self, actor, collider):
        from pxr import PhysicsSchemaTools

        if collider not in self.shapes:
            name = PhysicsSchemaTools.intToSdfPath(actor).name
            path = str(PhysicsSchemaTools.intToSdfPath(collider))
            self.shapes[collider] = name, "_DIP_rubber_link/" in path
        return self.shapes[collider]

    def observe(self):
        poses = self.sim.hand.get_link_transforms()[0]
        self.elbow = max(self.elbow, poses[self.elbows, 2].max())
        headers, points = self.sim.sim.get_contact_report()
        for h in headers:
            if not h.num_contact_data:
                continue
            a, pad_a = self.shape(h.actor0, h.collider0)
            b, pad_b = self.shape(h.actor1, h.collider1)
            key = (a, b, "soft" if pad_a or pad_b else "rigid")
            start = h.contact_data_offset
            for i in range(start, start + h.num_contact_data):
                point = points[i]
                if point.separation >= 0 and not any(point.impulse):
                    continue
                self.depth[key] = max(self.depth.get(key, 0.0), -1000 * point.separation)

    def before_step(self):
        sim = self.sim
        if sim.clock:
            self.observe()
        part = sim.clock % 8 + 1
        self.command[0, sim.ids] = self.previous + (sim.target - self.previous) * (part / 8)
        sim.hand.set_dof_position_targets(self.command, self.instance)
        if part == 8:
            self.previous = sim.target

    def verify(self):
        from .tabletop.safety import verify_motion

        self.observe()
        return verify_motion(self.elbow, self.depth, self.links, worktops=("Table",))
