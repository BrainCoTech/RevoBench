"""Full-rate contact checks for the desk drawer and pen organizer."""

from .stack import contact_body
from .tabletop.safety import reporting_links, require, verify_motion


class DeskContacts:
    def __init__(self, sim):
        self.sim = sim
        self.links = reporting_links(sim)
        require(len(self.links) == 66, "Incomplete desk robot")
        self.elbows = [sim.meta.link_names.index("Link4_" + side) for side in "LR"]
        self.last = 0
        self.high = 0.0
        self.depth = {}

    def sample(self):
        # Called before the next substep, and once after the last fetch of each skill.
        if self.last == self.sim.clock:
            return
        require(self.last + 1 == self.sim.clock, "Missing desk physics sample")
        self.last = self.sim.clock
        poses = self.sim.hand.get_link_transforms()[0]
        self.high = max(self.high, float(poses[self.elbows, 2].max()))
        heads, points = self.sim.sim.get_contact_report()
        for head in heads:
            if not head.num_contact_data:
                continue
            a, soft_a = contact_body(head.actor0, head.collider0)
            b, soft_b = contact_body(head.actor1, head.collider1)
            key = a, b, "soft" if soft_a or soft_b else "rigid"
            start = head.contact_data_offset
            for j in range(start, start + head.num_contact_data):
                point = points[j]
                depth = -1000 * point.separation
                if depth <= 0 and not any(point.impulse):
                    continue
                self.depth[key] = max(self.depth.get(key, 0.0), depth)

    def verify(self):
        self.sample()
        return verify_motion(self.high, self.depth, self.links, worktops=("Table",))
