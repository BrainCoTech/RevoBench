"""Grasp the swinging handle, carry the bucket and leave it upright on the table."""

import numpy as np
from pxr import Gf
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP

# Right arm, thumb and index for a pinch around the settled crossbar.
# fmt: off
OPEN = [
    0.8223254, -0.7964248, -0.7497871, -1.1795123, -1.1851511, 0.8191474, -0.8662257,
    1.1994072, 1.2983689, 1.2037405, -0.26179, -0.15999, -0.17449, 0.7806277, 0.0000045, 1.0115368,
]
GRIP = [
    0.60677, -0.83471, -0.45818, -1.04327, -1.15571, 0.66374, -0.93583,
    1.2972898, 1.283862, 1.1000306, -0.26179, -0.15999, -0.17449, 1.1053004, -0.0000757, 0.7866223,
]
# fmt: on
GOAL = np.array([0.15, -0.08])


def path(sim):
    def shift(q, delta):
        return sim.shift(q, [[0, 0, 0], delta])

    def pinch(pose):
        q = sim.home.copy()
        q[1] = [*pose, *([0, 1.3, 1.3, 0.8] * 3)]
        return q

    opened, grip = pinch(OPEN), pinch(GRIP)
    outside = shift(opened, [0.06, 0, 0])
    high = outside.copy()
    high[1, :7] = [0.7247, -0.666239, -0.875469, -1.252356, -1.162521, 1.0471, -0.971141]
    # Approach from the right with the elbow below the shoulder.
    side = (sim.home + high) / 2
    side[1, :7] = [1.21, -0.59, -1.36, -1.76, -0.57, 0.55, -0.46]
    yield side, 88, "Reaching"
    yield high, 85, "Reaching"
    yield outside, 69, "Lowering hand"
    yield opened, 54, "Aligning"
    yield grip, 66, "Grasping"

    # Follow the hinge arc to just short of vertical. Gravity does the rest.
    radial = np.array([0.11993838, 0, -0.01535108])
    angle = np.arctan2(-radial[0], radial[2]) * 0.93
    # Roll the wrist about the crossbar as it rises so the forearm stays low.
    bar = [0.123, 0.4955, 1.038]
    wrist = sim.palms(grip)[1, :3, 3] - bar
    turn = Rotation.from_euler("y", 16 / 12, degrees=True)
    q, prev = grip, radial
    for a in np.linspace(0, angle, 13)[1:]:
        point = Rotation.from_rotvec([0, a, 0]).apply(radial)
        rotated = turn.apply(wrist)
        q = sim.shift(q, [[0, 0, 0], point - prev + rotated - wrist], [[0, 0, 0], turn.as_rotvec()])
        wrist = rotated
        yield q, 15, "Raising handle"
        prev = point

    # The suspended bucket hangs off-centre relative to the fingertips.
    travel = np.r_[GOAL - [0.036, 0.024], 0]
    for delta, ticks, label in (
        ([0, 0, 0.14], 22, "Lifting"),
        (travel, 15, "Carrying"),
        ([0, 0, -0.14], 10, "Lowering"),
    ):
        for _ in range(12):
            q = shift(q, np.asarray(delta) / 12)
            yield q, ticks, label
    released = q.copy()
    released[1, 7:] = opened[1, 7:]
    yield released, 60, "Releasing"
    clear = shift(released, [0.1, 0, 0])
    yield clear, 81, "Withdrawing"
    yield shift(clear, [0, 0, 0.1]), 78, "Withdrawing"


class Bucket:
    actions = ("Carry Bucket",)
    target = "handle"

    def __init__(self, sim):
        self.unit = sim.view.create_articulation_view("/bucket/base")
        if self.unit.shared_metatype.fixed_base:
            raise RuntimeError("Bucket is fixed")
        obj = sim.stage.GetPrimAtPath("/World/Objects/bucket")
        self.origin = np.asarray(obj.GetAttribute("xformOp:translate").Get())
        self.scale = np.asarray(obj.GetAttribute("xformOp:scale").Get())
        self.links = [
            obj.GetChild("Model").GetChild(n) for n in self.unit.shared_metatype.link_names
        ]
        names = [
            n
            for n in sim.meta.link_names
            if n.endswith(("MCP_Link", "PIP_Link", "DIP_Link", "hand_base_link"))
            or n.startswith(("Link3_", "Link4_", "Link5_", "Link6_", "Link7_"))
        ]
        self.contact = sim.view.create_rigid_contact_view(
            ["/bucket/link_0", "/bucket/base", "/Table"], [[f"{BODY}/{n}" for n in names]] * 3
        )
        self.arm = [i for i, n in enumerate(names) if n.startswith("Link") or "hand_base" in n]
        self.right = [i for i, n in enumerate(names) if n.startswith("right_")]
        self.forces = []

    def show(self):
        for obj, pose in zip(self.links, self.unit.get_link_transforms()[0]):
            pos = (pose[:3] - self.origin) / self.scale
            obj.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pos))
            obj.GetAttribute("xformOp:orient").Set(
                Gf.Quatd(*pose[[6, 3, 4, 5]].tolist()).GetNormalized()
            )

    def before_step(self):
        force = np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)
        if force.max() > 80 or force[2, self.arm].max() > 2:
            raise RuntimeError("Contact limit exceeded")
        self.forces.append((force[0, self.right].sum(), force[:2].sum()))

    def run(self, sim, index):
        yield from sim.move(sim.home, 60, "Settling handle")
        start = self.unit.get_root_transforms()[0, :3].copy()
        hinge = self.unit.get_dof_positions()[0, 0]
        poses, ticks, labels = zip(*path(sim))
        edges = np.cumsum([0, *ticks])
        curve = PchipInterpolator(edges, np.stack([sim.home, *poses]))
        raised = False
        lifted = supported = stable = 0
        for t in range(1, edges[-1] + 1):
            q = curve(t)
            if np.max(np.abs(q[:, :7] - sim.target[:, :7])) * 60 > 1.2:
                raise RuntimeError("Arm speed limit exceeded")
            label = labels[np.searchsorted(edges, t) - 1]
            self.forces.clear()
            sim.step(q, label)
            # Include the final substep and exclude the previous frame's sample.
            self.before_step()
            load, touch = np.mean(self.forces[1:], axis=0)
            pose = self.unit.get_root_transforms()[0]
            delta = pose[:3] - start
            if 1 - 2 * np.dot(pose[3:5], pose[3:5]) <= np.cos(np.deg2rad(25)):
                raise RuntimeError("Bucket tipped")
            raised |= hinge - self.unit.get_dof_positions()[0, 0] >= 0.61
            if delta[2] >= 0.06:
                if not raised:
                    raise RuntimeError("Handle not raised")
                lifted += 1
                supported += int(load > 0.1)
            if label == "Withdrawing":
                settled = (
                    touch < 0.15
                    and np.linalg.norm(delta[:2] - GOAL) < 0.05
                    and abs(delta[2]) < 0.015
                    and np.linalg.norm(self.unit.get_root_velocities()[0, :3]) < 0.03
                )
                stable = stable + 1 if settled else 0
            yield label
        if not lifted or supported < 0.6 * lifted:
            raise RuntimeError("Lost handle")
        if stable < 30:
            raise RuntimeError("Bucket not settled at goal")
