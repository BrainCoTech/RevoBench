"""Build a marked maple, walnut and beech tower with the right hand."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import joint_spline, reach
from .tabletop.safety import reporting_links, require, verify_hand_posture, verify_motion

# The fruit basket controller also uses this reference thumb/index pinch.
ARM = (1.23213, -1.20117, -1.11162, -1.55102, 0.90271, 0.37015, -0.56560)
OPEN = (1.46846, 1.4267, 0.11473, 0.59471, 0.33061, -0.1735, 0.46313, 0.05924, 1.01282)
GRIP = (1.47414, 1.42668, 0.66090, 0.38210, 0.01069, -0.1735, 0.69369, 0.43753, 0.76270)
# fmt: off
CURL = (
    0.00377, 1.29628, 1.21367, 1.13666,
    0.02827, 1.53772, 1.08827, 1.08919,
    0.1735, 1.582, 1.46269, 1.12,
)
# fmt: on

BLOCKS = ("object_0_primitive_cube", "object_2_primitive_cylinder", "object_1_primitive_cube")
HEIGHTS_MM = np.array([56.0, 62.0, 43.0])
TABLE_MM = 822.5
BASE_XY_MM = (50, 630)
SUBSTEPS = 8
HZ = 480

# Palm translation (mm), xyzw and finger angles (rad) at first pad contact.
# Coordinates are relative to the pinch centre, with the thumb on the -Y side.
# The web and index face the painted end. The thumb opposes the middle,
# ring and little pads along the barrel, leaving both bevels free.
# fmt: off
BARREL = (
    (-8.349923, -78.216610, 133.402029),
    (0.6384325806, -0.5617259641, -0.4052269837, -0.3356469468),
    (
        1.83578438, 1.24936034, 0.23505036, 0.33886314, 0.54504582,
        -0.163, 0.55, 0.72, 0.42,
        -0.26807312, 0.59566174, 0.88863282, 0.34717978,
        -0.24638796, 0.61669854, 0.84916869, 0.30728089,
        -0.18671197, 0.70259933, 0.39847828, 0.55535729,
    ),
)
CUBE = (
    (9.4575, -76.74511, 135.87994),
    (0.6205840992, -0.5771551367, -0.4041192756, -0.3441728274),
    (
        1.72407452, 1.35093971, 0.25107777, 0.37988377, 0.52877,
        -0.12740015, 0.40233881, 0.08917915, 0.89214516,
        -0.12860066, 0.75210554, 0.71993236, 0.39115055,
        -0.11594014, 0.76708182, 0.62950801, 0.46682185,
        -0.0874918, 0.40918846, 0.08404063, 0.87592065,
    ),
)
# fmt: on


def fingers(grasp, closed):
    q = np.array(grasp[2])
    if grasp is BARREL:
        q[[2, 10, 14, 18]] += (
            [0.108, 0.038, 0.037, 0.043] if closed else [-0.15, -0.097, -0.096, -0.103]
        )
    else:
        q[[2, 10, 14]] += (1.0 if closed else -1.6) * np.array([0.103, 0.052, 0.052])
    return q


def solve(sim, grasp, point, seed):
    """Solve around a pinch point (x, y, height above table in mm, yaw and pitch in degrees)."""
    x, y, z, yaw, pitch = point
    turn = Rotation.from_euler("ZY", [yaw, pitch], degrees=True)
    goal = np.eye(4)
    goal[:3, :3] = (turn * Rotation.from_quat(grasp[1])).as_matrix()
    goal[:3, 3] = (turn.apply(grasp[0]) + [x, y, TABLE_MM + z]) * 0.001
    links, axes, mount = sim.arms[1]
    chain = links.copy()
    angles = axes * (seed - sim.home[1, :7])[:, None]
    chain[:, :3, :3] = links[:, :3, :3] @ Rotation.from_rotvec(angles).as_matrix()
    low, high = sim.bounds[1, :7].T - seed
    delta = reach(chain, axes, mount, low, high, goal)
    require(delta is not None, "Unreachable stack waypoint")
    return seed + delta


def above(point, height):
    return np.asarray(point) + [0, 0, height, 0, 0]


def plan(sim, index):
    """Generate 60 Hz arm and finger targets. Only the wrist follows the waypoints."""
    rows = []
    q = sim.target[1]
    grasp = point = None
    carrying = False

    def add(label, commands):
        nonlocal q
        for q in commands:
            rows.append((label, q, carrying))

    def swing(label, target, seed, ticks, *via):
        nonlocal point
        point = target
        arm = solve(sim, grasp, point, seed)
        hand = fingers(grasp, carrying)
        nodes = [(n, np.r_[angles, hand]) for n, angles in via]
        add(label, joint_spline(q, *nodes, (ticks, np.r_[arm, hand])))

    def line(label, ticks, target, seed=None):
        nonlocal point
        start = q[:7]
        for t in joint_spline(np.zeros(1), (ticks, [1.0])).ravel():
            # Bias long reaches toward the next elbow configuration.
            guess = q[:7] if seed is None else (1 - t) * start + t * np.asarray(seed)
            arm = solve(sim, grasp, (1 - t) * point + t * np.asarray(target), guess)
            add(label, [np.r_[arm, q[7:]]])
        point = target

    def pick(start, lower, seed=None, close=32):
        nonlocal carrying
        line("Lower hand", lower, start, seed)
        add("Grasp", joint_spline(q, (close, np.r_[q[:7], fingers(grasp, True)])))
        add("Grip", [q] * 8)
        carrying = True

    def place(end, lower, seat, clear, height, *, release):
        nonlocal carrying
        # Allow for deflection of the loaded fingertips as the wood meets its support.
        line("Lower block", lower, above(end, 11))
        line("Set down", seat, above(end, -0.4))
        add("Seat", [q] * 12)
        carrying = False
        add("Release", joint_spline(q, (release, np.r_[q[:7], fingers(grasp, False)])))
        line("Withdraw", clear, above(end, height))

    if index == 0:
        # The horizontal cylinder points left. A turn about +Y stands it
        # on its unpainted end while keeping the stripe facing the viewer.
        grasp = BARREL
        start = np.array([184, 558, 24.48, 0, 0])
        overhand = [1.36, -1.31, -0.9, -1.6, 1.1, 0.66, -0.6]
        turning = [1.31, -0.92, -1.1, -1.74, 0.32, 0.41, -0.4]
        upright = [1.25, -0.98, -0.82, -1.3, -0.9, -0.37, -0.7]
        swing("Approach barrel", above(start, 91), overhand, 104)
        pick(start, 42, close=34)

        # Round the entire lifting arc with one spline. The hand stays closed
        # from the desk to the maple block, including the final load transfer.
        end = [50.8, 630.25, 87, 0, 90]
        swing(
            "Turn upright",
            above(end, 54),
            upright,
            20,
            (34, solve(sim, grasp, [178, 558, 74, 0, 12], overhand)),
            (36, solve(sim, grasp, [116, 586, 141, 0, 46], turning)),
            (31, solve(sim, grasp, [65, 620, 145, 0, 77], upright)),
        )
        place(end, 33, 26, 44, 82, release=38)
    else:
        grasp = CUBE
        start = np.array([-6, 503, 21.5, 0, 0])
        end = [*BASE_XY_MM, 139.5, 0, 0]
        # Clear the painted rim with the little finger as the palm turns down.
        swing(
            "Reach for cube",
            above(start, 140),
            [1.14, -1.7, -0.94, -1.48, 1.2, 0.92, -0.86],
            62,
            (50, [1.027, -1.287, -0.833, -1.618, 0.312, 0.388, -0.588]),
        )
        pick(start, 62, [1.13, -1.78, -0.85, -1.4, 1.3, 0.76, -0.65])
        line("Lift", 73, above(start, 182))
        line("Align cube", 60, above(end, 68), [0.94, -1.5, -0.91, -1.3, 1.1, 0.64, -0.63])
        place(end, 42, 28, 48, 90, release=32)
        add("Return home", joint_spline(q, (115, sim.home[1])))

    add("Check stack", [q] * (120 if index else 60))
    commands = np.stack([sim.target[1], *(row[1] for row in rows)])
    low, high = sim.bounds[1].T
    require(np.all((low <= commands) & (commands <= high)), "Stack joint limit")
    require(abs(np.diff(commands, axis=0)).max() * HZ / SUBSTEPS <= 2, "Stack joint speed")
    return rows


def has_grip(loads):
    loaded = {name for name, f in loads.items() if name.startswith("right_") and f > 0.1}
    return "right_thumb_DIP_Link" in loaded and len(loaded) >= 3


def verify_transfer(on_table, on_base, gripping, cylinder, hand):
    """Check the measured support transitions at 480 Hz, independent of plan labels."""
    desk, base, grip = (np.flatnonzero(mask) for mask in (on_table, on_base, gripping))
    require(len(desk) and len(base) and len(grip), "Missing cylinder contact history")
    lift, seat = desk[-1] + 1, base[0]
    grasps = 1 + int(np.count_nonzero(np.diff(grip) > 1))
    require(
        len(desk) == lift and lift < seat and all(on_base[seat:]),
        "Cylinder must go directly from table to base",
    )
    require(
        grasps == 1 and grip[0] < lift and grip[-1] >= seat,
        "Cylinder requires one continuous grasp",
    )
    axes = Rotation.from_quat(cylinder).as_matrix()[:, :, 2]
    require(
        abs(axes[lift, 2]) < 0.05
        and np.any((axes[lift:seat, 2] > 0.65) & (axes[lift:seat, 2] < 0.75))
        and axes[seat - 1, 2] > 0.999,
        "Cylinder must turn upright in the air",
    )
    posture = verify_hand_posture(hand, "right", gripping, tool_axes=axes, min_web_cos=0.95)
    return {"cylinder_grasps": grasps, "airborne_steps": int(seat - lift), **posture}


def verify_stack(poses, velocities, support, touching):
    """Verify every post-withdrawal substep, ordered maple, walnut, then beech.

    Each support column contains the measured normal force at the interface
    below that block, including the tabletop under the base.
    """
    poses = np.asarray(poses, dtype=float)
    velocities = np.asarray(velocities)
    support = np.asarray(support)
    touching = np.asarray(touching)
    require(poses.ndim == 3 and poses.shape[2] == 7, "Invalid block transforms")
    steps, count, _ = poses.shape
    require(count in (2, 3) and steps >= HZ, "Incomplete settling window")
    require(
        velocities.shape == (steps, count, 6)
        and support.shape == (steps, count)
        and touching.shape == (steps,)
        and all(np.isfinite(a).all() for a in (poses, velocities, support)),
        "Incomplete stack measurements",
    )
    require(not touching.any(), "Hand still supporting stack")
    require(np.all(support > 0.1), "Lost support under block")
    require(np.linalg.norm(velocities[..., :3], axis=-1).max() < 0.005, "Block sliding")
    require(np.linalg.norm(velocities[..., 3:], axis=-1).max() < 0.08, "Block turning")

    xyz = poses[..., :3] * 1000
    heights = HEIGHTS_MM[:count]
    require(np.linalg.norm(xyz[:, 0, :2] - BASE_XY_MM, axis=-1).max() < 2, "Base moved")
    offsets = np.linalg.norm(np.diff(xyz[..., :2], axis=1), axis=-1)
    require(
        offsets.max() < 2 and np.linalg.norm(xyz[:, -1, :2] - xyz[:, 0, :2], axis=-1).max() < 2,
        "Off-centre stack",
    )
    expected = TABLE_MM + heights.cumsum() - heights / 2
    require(np.max(np.abs(xyz[..., 2] - expected)) < 0.5, "Wrong stack height")
    require(np.linalg.norm(xyz - xyz[0], axis=-1).max() < 0.5, "Stack drifted after release")

    # Local +Z is the painted end. Local +Y points along the arrow and out
    # through the stripe, so even a half-turn of a symmetric solid matters.
    quat = poses[..., 3:].reshape(-1, 4)
    require(np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-5), "Invalid block rotation")
    axes = Rotation.from_quat(quat).as_matrix().reshape(steps, count, 3, 3)
    tilt = np.degrees(np.arccos(np.clip(axes[..., 2, 2], -1, 1)))
    yaw = np.degrees(np.arctan2(-axes[..., 0, 1], axes[..., 1, 1]))
    require(tilt.max() < 1.5, "Painted face tilted or inverted")
    require(abs(yaw).max() < 3 and np.ptp(yaw, axis=1).max() < 3, "Misaligned arrows or stripes")
    return {
        "settle_steps": steps,
        "max_offset_mm": float(offsets.max()),
        "max_tilt_deg": float(tilt.max()),
        "max_yaw_error_deg": float(np.ptp(yaw, axis=1).max()),
        "height_mm": float(xyz[-1, -1, 2] + heights[-1] / 2 - TABLE_MM),
    }


@lru_cache(maxsize=256)
def contact_body(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    return name, "_DIP_rubber_link/" in path


SUPPORTS = {
    frozenset((below, block)): i
    for i, (below, block) in enumerate(zip(("Table", *BLOCKS[:-1]), BLOCKS))
}


class Stack:
    robot = "tabletop_revotron"
    actions = ("Stack Cylinder", "Stack Cube")
    targets = BLOCKS[1:]
    target = targets[0]

    def __init__(self, sim):
        from .physics import STEP

        self.sim = sim
        self.links = reporting_links(sim)
        require(
            len(self.links) == 66 and sim.ids.size == 56 and STEP == 1 / HZ,
            "Unexpected stack physics setup",
        )
        self.elbows = [sim.meta.link_names.index(f"Link4_{side}") for side in "LR"]
        self.palm = sim.meta.link_names.index("right_hand_base_link")
        self.blocks = [sim.view.create_rigid_body_view("/" + name) for name in BLOCKS]
        self.models = [sim.stage.GetPrimAtPath("/World/Objects/" + name) for name in BLOCKS]
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.zeros(1, np.int32)
        # The private solver loads the frozen model without the scene layer.
        # Apply the scene's initial orientation once, before the first command.
        orientation = self.models[1].GetAttribute("xformOp:orient").Get()
        cylinder = self.blocks[1].get_transforms().copy()
        cylinder[0, 3:] = (*orientation.GetImaginary(), orientation.GetReal())
        self.blocks[1].set_transforms(cylinder, self.instances)
        self.max_elbow = 0.0
        self.pair_depth = {}
        self.completed = 0
        self.result = None

    def show(self):
        from .physics import show_pose

        for model, block in zip(self.models, self.blocks):
            show_pose(model, block.get_transforms()[0])

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        q = self.previous + (self.sim.target - self.previous) * (self.part / SUBSTEPS)
        self.drive[0, self.sim.ids] = q
        self.sim.hand.set_dof_position_targets(self.drive, self.instances)

    def sample(self):
        """Read each fetch exactly once, including the eighth substep of a tick."""
        links = self.sim.hand.get_link_transforms()[0]
        self.max_elbow = np.maximum(self.max_elbow, links[self.elbows, 2].max())
        support = np.zeros(3)
        touching = False
        on_table = False
        loads = {}
        heads, data = self.sim.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, pad_a = contact_body(h.actor0, h.collider0)
            b, pad_b = contact_body(h.actor1, h.collider1)
            key = (a, b, "soft" if pad_a or pad_b else "rigid")
            pair = frozenset((a, b))
            level = SUPPORTS.get(pair)
            barrel_on_table = pair == {"Table", BLOCKS[1]}
            start = h.contact_data_offset
            for j in range(start, start + h.num_contact_data):
                c = data[j]
                force = abs(sum(c.impulse[k] * c.normal[k] for k in range(3))) * HZ
                depth = -1000 * c.separation
                if force == 0 and depth <= 0:
                    continue
                self.pair_depth[key] = max(self.pair_depth.get(key, 0.0), depth)
                if level is not None:
                    support[level] += force * abs(c.normal[2])
                if barrel_on_table and force > 0:
                    on_table = True
                if a in self.links or b in self.links:
                    touching = True
                    if (pad_a and b == self.payload) or (pad_b and a == self.payload):
                        finger = a if pad_a else b
                        loads[finger] = loads.get(finger, 0.0) + force

        for finger, force in loads.items():
            self.loads[finger] = self.loads.get(finger, 0.0) + force / SUBSTEPS
        if self.completed == 0:
            cylinder = self.blocks[1].get_transforms()[0, 3:].copy()
            self.transfer.append(
                (on_table, support[1] > 0, has_grip(loads), cylinder, links[self.palm, 3:].copy())
            )

        if self.released:
            count = self.completed + 2
            require(not touching and np.all(support[:count] > 0.1), "Stack lost free support")
            if self.checking:
                bodies = self.blocks[:count]
                poses = np.stack([b.get_transforms()[0] for b in bodies])
                speeds = np.stack([b.get_velocities()[0] for b in bodies])
                self.samples.append((poses, speeds, support[:count], touching))

    def run(self, sim, index):
        require(
            sim is self.sim and index in (0, 1) and index == self.completed,
            "Stack the cylinder before the cube, or reset the scene",
        )
        self.payload = self.targets[index]
        if index == 0:
            start = self.blocks[1].get_transforms()[0]
            axes = Rotation.from_quat(start[3:]).as_matrix()
            require(
                abs(axes[2, 2]) < 0.001 and axes[0, 2] < -0.999 and axes[1, 1] > 0.999,
                "Cylinder must start horizontal with the painted end left and stripe forward",
            )
        self.samples = []
        self.transfer = []
        self.released = False
        lifted = False
        for label, right, carrying in plan(sim, index):
            self.checking = label == "Check stack"
            self.released = self.released or (label == "Withdraw" and lifted)
            self.previous = sim.target.copy()
            self.part = 0
            self.loads = {}
            q = sim.home.copy()
            q[1] = right
            sim.step(q, label)
            self.sample()
            if carrying:
                require(has_grip(self.loads), "Grip slipped")
                center = self.blocks[index + 1].get_transforms()[0, :3] * 1000
                if np.linalg.norm(center[:2] - BASE_XY_MM) < 10:
                    lifted |= center[2] > TABLE_MM + HEIGHTS_MM[: index + 2].sum() + 10
            yield label

        require(lifted, "Block did not clear stack")
        self.result = verify_stack(*zip(*self.samples))
        if index == 0:
            self.result.update(verify_transfer(*zip(*self.transfer)))
        self.result.update(
            verify_motion(self.max_elbow, self.pair_depth, self.links, worktops=("Table",))
        )
        self.completed += 1
