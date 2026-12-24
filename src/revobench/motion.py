"""Kinematic jogging of the flat RevoTron visual links in the current USD session."""

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation

from . import ROBOT

AXES = ("X", "Y", "Z", "Rx", "Ry", "Rz")
# Local flexion axes in the pinned RevoTron MT model. Right hands mirror X and Z.
FLEX = {
    "Thumb": (-0.1426288, 0.0001688, 0.9897762),
    "Index": (-0.0571897, 0.9964829, 0.0612461),
    "Middle": (-0.0191009, 0.9996087, 0.0204333),
    "Ring": (0.0191009, 0.9996087, -0.0204333),
    "Little": (0.0571897, 0.9964829, -0.0612461),
}


def joint_spline(start, *waypoints):
    """Sample one command per tick, rounding corners and resting at the two ends."""
    durations, goals = zip(*waypoints)
    times = np.cumsum((0, *durations))
    q = np.stack((start, *goals))
    # Triple inner knots give a C2 quintic. Control points stay between joint limits.
    controls = np.repeat(q[:, None], 3, axis=1)
    controls[1:-1, 0] += 0.36 * (q[:-2] - q[1:-1])
    controls[1:-1, 2] += 0.36 * (q[2:] - q[1:-1])
    knots = np.repeat(np.r_[0, times, times[-1]], 3)
    path = BSpline(knots, controls.reshape(-1, *q.shape[1:]), 5)
    return path(np.arange(1, times[-1] + 1))


def forward(links, axes, delta):
    """Rotate at each joint origin and compose the chain from its fixed base."""
    result = links.copy()
    result[:, :3, :3] = links[:, :3, :3] @ Rotation.from_rotvec(axes * delta[:, None]).as_matrix()
    for i in range(1, len(result)):
        result[i] = result[i - 1] @ result[i]
    return result


def reach(links, axes, hand, low, high, goal):
    # Damped least squares for the six world-space components of the palm pose.
    delta = np.zeros(7)
    for _ in range(16):
        arm = forward(links, axes, delta)
        tip = arm[-1] @ hand
        turn = Rotation.from_matrix(goal[:3, :3] @ tip[:3, :3].T).as_rotvec()
        error = np.r_[goal[:3, 3] - tip[:3, 3], 0.2 * turn]
        if np.linalg.norm(error) < 1e-6:
            return delta
        z = arm[:, :3, 2] * axes[:, 2:3]
        jac = np.c_[np.cross(z, tip[:3, 3] - arm[:, :3, 3]), 0.2 * z].T
        step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
        delta = np.clip(delta + np.clip(step, -0.2, 0.2), low, high)
    return None


def arm_solver(links, rotations, hand, sign, key):
    # Each arm joint rotates about its local Z. Recover its angle from the
    # mounted frame so all scenes, including a posed arm, use the same limits.
    mounts = Rotation.from_euler(
        "xyz",
        [[0, 0, sign * 90], [90, 0, 0], [-90, 0, 0], *[[-90, 0, 180]] * 2, *[[90, -90, 0]] * 2],
        degrees=True,
    )
    signs = np.array([sign, 1, sign, 1, sign, 1, sign])
    axes = signs[:, None] * np.array([0, 0, 1])
    angles = (mounts.inv() * rotations).as_rotvec()[:, 2] * signs
    low = np.array([-3.1067, -2.0944, -3.1067, -2.5307, -3.1067, -1.0472, -1.5708]) - angles
    high = np.array([3.1067, 2.0944, 3.1067, 1.0472, 3.1067, 1.0472, 1.5708]) - angles
    direction = np.eye(3)[AXES.index(key) % 3]
    palm = forward(links, axes, np.zeros(7))[-1] @ hand[0]

    def solve(value):
        goal = palm.copy()
        if key in AXES[3:]:
            if abs(value) > 180:
                return None
            goal[:3, :3] = (
                Rotation.from_rotvec(direction * np.radians(value)).as_matrix() @ palm[:3, :3]
            )
        else:
            goal[:3, 3] += direction * value / 1000
        delta = reach(links, axes, hand[0], low, high, goal)
        if delta is None:
            return None
        arm = forward(links, axes, delta)
        return np.concatenate((arm, arm[-1] @ hand))

    return solve


def finger_solver(links, rotations, sign, key):
    axis = np.array(FLEX[key]) * [sign, 1, sign]
    angles = rotations.as_rotvec() @ axis
    # Leave thumb opposition and finger spread intact. Flex MCP, PIP and DIP together.
    limits = [76.15, 88.99, 100.93] if key == "Thumb" else [90.69, 91.67, 91.54]

    def solve(value):
        delta = np.clip(angles + np.radians(value), 0, np.radians(limits)) - angles
        return forward(links, axis, delta)

    return solve


def begin_drag(stage, layer, side, key):
    """Snapshot the selected chain once. Every drag offset is relative to this pose."""
    robot = stage.GetPrimAtPath(ROBOT)
    sign = 1 if side == "left" else -1
    if key in AXES:
        suffix = side[0].upper()
        base = robot.GetChild("Base_" + suffix)
        joints = [robot.GetChild(f"Link{i}_{suffix}") for i in range(1, 8)]
        palm = robot.GetChild(side + "_hand_base_link")
        other = [p for p in robot.GetChildren() if p.GetName().startswith(side + "_") and p != palm]
        moved = [*joints, palm, *other]
    else:
        prefix = f"{side}_{key.lower()}_"
        base = robot.GetChild(prefix + ("CMR_Link" if key == "Thumb" else "MPR_Link"))
        joints = moved = [robot.GetChild(prefix + j + "_Link") for j in ("MCP", "PIP", "DIP")]

    cache = UsdGeom.XformCache()
    world = np.array([cache.GetLocalToWorldTransform(p) for p in [base, *moved]]).transpose(0, 2, 1)
    n = len(joints)
    links = np.linalg.inv(world[:n]) @ world[1 : n + 1]
    rotations = Rotation.from_matrix(links[:, :3, :3])
    links[0] = world[1]
    if key in AXES:
        solve = arm_solver(links, rotations, np.linalg.inv(world[n]) @ world[n + 1 :], sign, key)
    else:
        solve = finger_solver(links, rotations, sign, key)
    step = 3 if key in AXES[:3] else 1
    return checked_drag(stage, layer, robot, cache, moved, n, solve, 0.0, step)


def checked_drag(stage, layer, robot, cache, moved, n, solve, previous, step):
    """Sweep a scalar jog or vector of joint angles before committing the edit."""
    from .self_collision import SelfCollision

    inverse = np.asarray(cache.GetLocalToWorldTransform(robot).GetInverse()).T
    attrs = [p.GetAttribute("xformOp:transform") for p in moved]
    collision = SelfCollision(robot, cache, moved, n)

    def apply(value):
        nonlocal previous
        # Subdivide mouse jumps so the hand cannot skip through another link.
        count = max(1, int(np.ceil(np.max(np.abs(value - previous)) / step)))
        poses = collision.sweep(solve, np.linspace(previous, value, count + 1)[1:])
        if poses is None:
            return False
        previous = value
        with Usd.EditContext(stage, layer), Sdf.ChangeBlock():
            for attr, matrix in zip(attrs, inverse @ poses):
                attr.Set(Gf.Matrix4d(matrix.T.tolist()))
        return True

    return apply
