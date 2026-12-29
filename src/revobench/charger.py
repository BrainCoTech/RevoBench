"""Seat a free, two-blade adapter by correcting the measured pose of its nose."""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from .tabletop.safety import (
    reporting_links,
    require,
    verify_hand_posture,
    verify_motion,
)

SOCKET = np.array([0.028, 0.541, 0.9175])
DIGITS = ("thumb", "index", "middle")
# Overhand left tripod. Thumb on the near cheek opposes the index (nose)
# and middle finger (cord end). Leave space between the two curled fingers.
ARM = (1.478500, -0.930376, -0.952411, -1.940043, 0.867601, 0.632286, -0.422706)
# fmt: off
OPEN = (
    1.531095, 1.426700, 0.254468, 0.565074, 0.236293,
    -0.113499, 0.605226, 0.055160, 0.897303,
    -0.120329, 0.407846, 0.814246, 0.450961,
)
GRIP = (
    1.548111, 1.426700, 0.755684, 0.324236, 0.063829,
    -0.089419, 0.821918, 0.184354, 0.766517,
    -0.122911, 0.623601, 1.038877, 0.137728,
)
CURL = (0, 1.36, 1.24, 0.92, -0.12, 1.28, 1.23, 0.93)
# fmt: on


def blade_fit(position, rotation):
    """Return shallowest tip depth and worst side/top wall excess in metres.

    Check the four long edges of each blade at the face, the start of the
    clipped tip and its end. The nose can sag slightly on release. Testing
    only its origin would miss both a skewed blade and a rolled plug.
    """
    axis = rotation.apply([1, 0, 0])
    if axis[0] < 0.99:
        return -np.inf, np.inf
    offset = position - SOCKET
    depth, excess = np.inf, -np.inf
    corners = np.array(list(product((-0.000775, 0.000775), (-1, 1))))
    for y in (-0.00635, 0.00635):
        sections = []
        for x, half_height in ((0.0163, 0.003175), (0.017, 0.002475)):
            local = np.column_stack(
                (np.full(4, x), y + corners[:, 0], corners[:, 1] * half_height)
            )
            sections.append(offset + rotation.apply(local))
        shoulder, tip = sections
        face = shoulder - shoulder[:, :1] * axis / axis[0]
        edges = np.vstack((face, shoulder, tip))
        depth = min(depth, tip[:, 0].min())
        error = np.abs(edges[:, 1:] - [y, 0]) - [0.001325, 0.003495]
        excess = max(excess, error.max())
    return float(depth), float(excess)


@lru_cache(maxsize=256)
def contact_part(actor, collider):
    from pxr import PhysicsSchemaTools

    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    if path.startswith("/receptacle/"):
        return "receptacle", False
    return PhysicsSchemaTools.intToSdfPath(actor).name, "_DIP_rubber_link/" in path


class Charger:
    actions = ("Plug In",)
    target = "charger"
    robot = "tabletop_revotron"

    def __init__(self, sim):
        self.sim = sim
        self.obj = sim.stage.GetPrimAtPath("/World/Objects/charger")
        self.body = sim.view.create_rigid_body_view("/charger")
        self.links = reporting_links(sim)
        self.elbows = [sim.meta.link_names.index("Link4_" + side) for side in "LR"]
        self.palm = sim.meta.link_names.index("left_hand_base_link")
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.array([0], np.int32)
        self.depths = {}
        self.max_elbow = 0.0
        self.hands = []
        self.axes = []
        self.grasping = False
        self.settled = None
        self.result = None

    def show(self):
        from .physics import show_pose

        show_pose(self.obj, self.body.get_transforms()[0])

    def pose(self):
        pose = self.body.get_transforms()[0]
        return pose[:3].copy(), Rotation.from_quat(pose[3:])

    def inserted(self, settled=None):
        pos, turn = self.pose()
        depth, excess = blade_fit(pos, turn)
        stable = settled is None or np.linalg.norm(pos - settled) <= 0.001
        return stable and 0.0155 <= depth <= 0.017 and excess <= 0.0001

    def sample(self):
        from .physics import STEP

        links = self.sim.hand.get_link_transforms()[0]
        height = links[self.elbows, 2].max()
        require(np.isfinite(height), "Invalid elbow pose")
        self.max_elbow = max(self.max_elbow, height)
        if self.grasping:
            self.hands.append(links[self.palm, 3:].copy())
            self.axes.append(self.pose()[1].apply([1, 0, 0]))

        heads, data = self.sim.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, soft_a = contact_part(h.actor0, h.collider0)
            b, soft_b = contact_part(h.actor1, h.collider1)
            pair = (a, b, "soft" if soft_a or soft_b else "rigid")
            for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = data[j]
                force = abs(sum(c.impulse[k] * c.normal[k] for k in range(3))) / STEP
                depth = -1000 * c.separation
                require(np.isfinite(force) and np.isfinite(depth), "Invalid contact")
                if force == 0 and depth <= 0:
                    continue
                self.depths[pair] = max(self.depths.get(pair, 0.0), depth)
                if "charger" in (a, b):
                    other = b if a == "charger" else a
                    if other in self.links:
                        self.held = True
                        for i, digit in enumerate(DIGITS):
                            if other == f"left_{digit}_DIP_Link":
                                self.loads[i] += force / 8
                    elif other == "receptacle":
                        self.socket_force += force / 8

    def before_step(self):
        # Read every fetch, including the eighth in move(). Only the robot
        # joint targets are interpolated between the 60 Hz controller ticks.
        if self.part:
            self.sample()
        self.part += 1
        q = self.previous + (self.sim.target - self.previous) * (self.part / 8)
        self.drive[0, self.sim.ids] = q
        self.sim.hand.set_dof_position_targets(self.drive, self.instances)

    def move(self, goal, ticks, label):
        for q in self.sim.interpolate(goal, ticks):
            self.part = 0
            self.previous = self.sim.target
            self.held = False
            self.loads = np.zeros(3)
            self.socket_force = 0.0
            status = self.sim.step(q, label)
            self.sample()
            require(self.socket_force < 8, "Plug blocked")
            if self.grasping:
                require(self.loads.min() > 0.04, "Lost three-finger grasp")
            if self.settled is not None:
                require(
                    not self.held and self.socket_force > 0,
                    "Plug must rest in the socket without hand contact",
                )
                require(self.inserted(self.settled), "Charger moved after release")
            yield status

    def align(self, gap, ticks, label):
        pos, turn = self.pose()
        # Rotate about the *measured* nose rather than the wrist. Let the
        # compliant grasp settle before measuring the next residual.
        radius = self.sim.palms(self.sim.target)[0, :3, 3] - pos
        adjust = turn.inv()
        delta = SOCKET - [gap, 0, 0] - pos + adjust.apply(radius) - radius
        goal = self.sim.shift(
            self.sim.target, [delta, np.zeros(3)], [adjust.as_rotvec(), np.zeros(3)]
        )
        yield from self.move(goal, ticks, label)
        yield from self.move(goal, 18, label)

    def run(self, sim, index):
        opened = sim.home.copy()
        opened[0] = (*ARM, *OPEN, *CURL)
        grip = opened.copy()
        grip[0, 7:20] = GRIP
        hover = sim.shift(opened, [[0, 0, 0.086], [0, 0, 0]])
        yield from self.move(hover, 115, "Approaching")
        yield from self.move(opened, 63, "Lowering hand")
        yield from self.move(grip, 50, "Grasping")
        self.grasping = True
        yield from self.move(grip, 20, "Grasping")
        lift = sim.shift(grip, [[0.015, 0.008, 0.073], [0, 0, 0]])
        yield from self.move(lift, 69, "Lifting")
        yield from self.move(lift, 19, "Lifting")
        require(self.pose()[0][2] > 0.91, "Charger slipped")
        carry = sim.shift(grip, [[0.103, 0.081, 0.074], [0, 0, 0]])
        yield from self.move(carry, 96, "Carrying")
        yield from self.move(carry, 24, "Carrying")
        for gap, ticks in ((0.032, 38), (0.021, 31), (0.019, 18)):
            yield from self.align(gap, ticks, "Aligning")
        for gap, ticks in ((0.010, 33), (0.00045, 44)):
            yield from self.align(gap, ticks, "Inserting")
        require(self.inserted(), "Plug misaligned")
        seated = blade_fit(*self.pose())[0]

        self.grasping = False
        # Follow the small settling motion as the pads unload. Start
        # retracting the opposing thumb before it can drag the nose sideways.
        release = sim.shift(sim.target, [[0.0006, -0.0008, -0.0014], [0, 0, 0]])
        release[0, 7:] = opened[0, 7:]
        release[0, 9] -= 0.060
        yield from self.move(release, 60, "Releasing")
        self.settled = self.pose()[0]
        clear = sim.shift(release, [[-0.007, 0, 0.093], [0, 0, 0]])
        yield from self.move(clear, 70, "Withdrawing")
        yield from self.move(hover, 100, "Clearing socket")
        yield from self.move(sim.home, 115, "Returning home")
        for status in self.move(sim.home, 120, "Checking plug"):
            speed = np.linalg.norm(self.body.get_velocities()[0, :3])
            require(speed < 0.01, "Plug did not settle")
            yield status

        self.result = verify_motion(self.max_elbow, self.depths, self.links, worktops=("Table",))
        self.result.update(
            verify_hand_posture(
                self.hands, "left", tool_axes=self.axes, min_down=0.5, min_web_cos=0.7
            )
        )
        self.result.update(seated_depth_m=seated, retained_depth_m=blade_fit(*self.pose())[0])
