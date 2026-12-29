"""Hold the wok, serve the food with a spatula and release both handles."""

from collections import defaultdict
from functools import lru_cache
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .tabletop.safety import RIGID_MM, reporting_links, require, verify_hand_posture, verify_motion

FOODS = ("meat_chunk_0", "meat_chunk_1", "potato_chunk_0", "carrot_slice", "mushroom_slice")
BODIES = ("cooking_pot", "spatula", "empty_bowl", *FOODS)
DIGITS = ("thumb", "index", "middle", "ring", "little")
SIDES = ("left", "right")
SUBSTEPS = 8
RATE = 480
GRASP = 186
RELEASE = 2469
PHASES = (
    (126, "Reaching for both handles"),
    (186, "Gripping wok and spatula"),
    (346, "Lifting spatula over rim"),
    (535, "Scooping potato and carrot"),
    (639, "Lifting vegetables"),
    (790, "Carrying vegetables"),
    (868, "Tipping vegetables into bowl"),
    (1047, "Returning to far wall"),
    (1210, "Following wall under mushroom"),
    (1279, "Lifting mushroom"),
    (1429, "Carrying mushroom"),
    (1517, "Tipping mushroom into bowl"),
    (1671, "Returning to near wall"),
    (1849, "Scooping beef and pork"),
    (1972, "Lifting meat"),
    (2122, "Carrying meat"),
    (2220, "Tipping meat into bowl"),
    (2391, "Returning spatula to table"),
    (RELEASE, "Lowering spatula"),
    (RELEASE + 46, "Releasing handles"),
    (2693, "Withdrawing hands"),
    (2753, "Checking bowl"),
)

# The bowl's nine rows of flat panels join these inner rings, in millimetres.
ANGLES = np.linspace(0, np.deg2rad(77), 10)
HEIGHT = 9 + 70 * (1 - np.cos(ANGLES))
RADIUS = 34 + 50 * np.sin(ANGLES)


def in_bowl(food, bowl, vertices_mm, velocity):
    """Check the whole cut against the inner wall in the moving bowl's frame."""
    if (
        not np.all(np.isfinite(velocity))
        or np.linalg.norm(velocity[:3]) >= 0.025
        or np.linalg.norm(velocity[3:]) >= 0.5
    ):
        return False
    world = Rotation.from_quat(food[3:]).apply(vertices_mm) + (food[:3] - bowl[:3]) * 1000
    x, y, z = Rotation.from_quat(bowl[3:]).inv().apply(world).T
    # Project onto the nearest of the 60 facet normals, then compare apothems.
    half = np.pi / 60
    angle = np.arctan2(y, x) % (2 * half) - half
    distance = np.hypot(x, y) * np.cos(angle)
    limit = np.interp(z, HEIGHT, RADIUS) * np.cos(half)
    return bool(
        z.min() >= HEIGHT[0] - RIGID_MM
        and z.max() <= HEIGHT[-1]
        and np.all(distance <= limit + RIGID_MM)
    )


@lru_cache(maxsize=2048)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    return name, "_DIP_rubber_link/" in path, path.rsplit("/", 1)[-1]


def plan(sim):
    """The motion layer contains only the 56 drive targets at 60 Hz."""
    from pxr import Usd

    path = Path(__file__).with_name("models") / "kitchen_motion.usdc"
    stage = Usd.Stage.Open(str(path))
    q = np.asarray(stage.GetDefaultPrim().GetAttribute("jointTargetsRad").Get()).reshape(-1, 2, 28)
    low, high = sim.bounds.transpose(2, 0, 1)
    require(np.all((low <= q) & (q <= high)), "Kitchen joint limit")
    require(np.max(abs(np.diff(q, axis=0))) * 60 <= 2, "Kitchen joint speed")
    require(len(q) == PHASES[-1][0], "Incomplete kitchen motion")
    return [(next(label for end, label in PHASES if i < end), row) for i, row in enumerate(q)]



class Kitchen:
    robot = "tabletop_revotron"
    actions = ("Serve from Wok",)
    target = "Wok + spatula"

    def __init__(self, sim):
        from .physics import STEP

        require(STEP == 1 / RATE, "Expected 480 Hz physics")
        self.sim = sim
        self.links = reporting_links(sim)
        require(len(self.links) == 66, "Incomplete robot reporting")
        names = sim.meta.link_names
        self.elbows = [names.index("Link4_" + side) for side in "LR"]
        self.palms = [names.index(side + "_hand_base_link") for side in SIDES]
        self.views = [sim.view.create_rigid_body_view("/" + name) for name in BODIES]
        require(all(view.count == 1 for view in self.views), "Missing kitchen object")
        self.models = [sim.stage.GetPrimAtPath("/World/Objects/" + name) for name in BODIES]
        self.food_meshes = [
            np.vstack([np.asarray(p.GetAttribute("points").Get()) for p in obj.GetChildren()])
            for obj in self.models[3:]
        ]
        sim.set_hand_friction(1.0, 0.9)
        self.plan = plan(sim)
        self.frames = []
        self.hand_pose = []
        self.command = np.empty((1, 56), np.float32)
        self.indices = np.zeros(1, np.int32)
        self.max_elbow = 0.0
        self.pair_depth = defaultdict(float)
        self.reports = 0
        self.result = None
        self.poses = self.read()
        self.initial = self.poses.copy()

    def read(self):
        return np.stack([view.get_transforms()[0] for view in self.views])

    def show(self):
        from .physics import show_pose

        for model, pose in zip(self.models, self.poses):
            show_pose(model, pose)

    def before_step(self):
        # Manipulation fetches one substep at a time. Sample the preceding one
        # before sending the next interpolated joint command.
        if self.part:
            self.sample()
        self.part += 1
        q = self.previous + (self.sim.target - self.previous) * (self.part / SUBSTEPS)
        self.command[0, self.sim.ids] = q
        self.sim.hand.set_dof_position_targets(self.command, self.indices)

    def sample(self):
        links = self.sim.hand.get_link_transforms()[0]
        self.max_elbow = max(self.max_elbow, float(links[self.elbows, 2].max()))
        self.poses = self.read()
        self.hand_pose.append((links[self.palms, 3:], self.poses[:2, 3:]))
        heads, data = self.sim.sim.get_contact_report()
        self.reports += 1
        for h in heads:
            if not h.num_contact_data:
                continue
            a, soft_a, ca = decode(h.actor0, h.collider0)
            b, soft_b, cb = decode(h.actor1, h.collider1)
            if b in self.links or (b == "spatula" and a in FOODS):
                a, b, ca, cb = b, a, cb, ca
            key = a, b, "soft" if soft_a or soft_b else "rigid"
            for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = data[j]
                v, n = c.impulse, c.normal
                force = abs(v[0] * n[0] + v[1] * n[1] + v[2] * n[2]) * RATE
                depth = -1000 * c.separation
                require(isfinite(force) and isfinite(depth), "Invalid kitchen contact")
                if force < 1e-6 and depth <= 0:
                    continue
                self.pair_depth[key] = max(self.pair_depth[key], depth)
                if a in self.links and b in BODIES[:2]:
                    side, _, part = a.partition("_")
                    digit = part.partition("_")[0]
                    i = BODIES.index(b)
                    if side == SIDES[i] and digit in DIGITS:
                        self.loads[i, DIGITS.index(digit)] += force / SUBSTEPS
                elif a == "spatula" and b in FOODS and ca.startswith("blade_"):
                    self.support[FOODS.index(b)] += force / SUBSTEPS

    def step(self):
        self.previous = self.sim.target
        self.part = 0
        self.loads = np.zeros((2, 5))
        self.support = np.zeros(len(FOODS))
        label, q = self.plan[len(self.frames)]
        self.sim.step(q, label)
        self.sample()
        self.frames.append((self.poses, self.loads, self.support))
        if label == "Checking bowl":
            for view, pose, vertices, name in zip(
                self.views[3:], self.poses[3:], self.food_meshes, FOODS
            ):
                require(
                    in_bowl(pose, self.poses[2], vertices, view.get_velocities()[0]),
                    f"{name} outside bowl or still moving",
                )
        return label

    def run(self, sim, index):
        require(sim is self.sim and index == 0 and not self.frames, "Reset the kitchen first")
        for _ in self.plan:
            yield self.step()
        self.result = self.verify()

    def verify(self):
        require(self.reports == SUBSTEPS * len(self.plan), "Missing kitchen contact reports")
        safety = verify_motion(self.max_elbow, self.pair_depth, self.links, worktops=("Table",))
        poses, loads, support = map(np.array, zip(*self.frames))
        hands, tools = map(np.array, zip(*self.hand_pose))
        held = slice(GRASP * SUBSTEPS, RELEASE * SUBSTEPS)
        posture = {}
        for i, side in enumerate(SIDES):
            axes = Rotation.from_quat(tools[held, i]).apply([-1, 0, 0])
            posture[side] = verify_hand_posture(
                hands[held, i], side, tool_axes=axes, min_down=0.25, min_web_cos=0.8
            )
        # Require opposed, load-bearing digits on both handles throughout the work.
        force = loads[GRASP:RELEASE]
        require(np.all(force[:, :, 0] > 0.05), "Thumb lost its handle")
        require(np.all((force[:, :, 1:] > 0.05).sum(2) >= 2), "Lost finger support")
        require(np.max(loads[-60:]) == 0, "Handles still held")
        drift = 1000 * np.linalg.norm(poses[:, 0, :2] - self.initial[0, :2], axis=1)
        require(drift.max() < 5, "Wok slid")
        # Count only blade-supported crossings between the two vessel rims.
        food = poses[:, 3:, :3]
        crossing = (
            (food[:, :, 0] > poses[:, 0, 0, None] + 0.135)
            & (food[:, :, 0] < poses[:, 2, 0, None] - 0.083)
            & (food[:, :, 2] > poses[:, 2, 2, None] + 0.065)
            & (support > 0.01)
        )
        ticks = crossing.sum(axis=0)
        require(np.all(ticks >= 5), "Missing supported transfer")
        return {
            "safety": safety,
            "posture": posture,
            "physics_steps": self.reports,
            "wok_drift_mm": float(drift.max()),
            "supported_ticks": dict(zip(FOODS, ticks.tolist())),
            "retained": list(FOODS),
        }
