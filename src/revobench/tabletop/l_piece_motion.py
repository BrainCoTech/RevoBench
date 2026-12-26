"""Cartesian waypoints in the opening frame, converted to 60 Hz RevoTron targets."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from ..motion import joint_spline, reach
from .safety import require
from .verify_l_piece import BASIS, GOAL, ORIGIN, START

# Right hand base, relative to the midpoint of the long arm's underside.
# The thumb opposes the four distal pads. The foot trails on the thumb side.
PALM = np.array(
    [
        [-0.02601607, -0.99867400, -0.04442306, 0.00699617],
        [-0.37271162, -0.03154377, 0.92741093, -0.08252690],
        [-0.92758246, 0.04068457, -0.37139676, 0.14880049],
    ]
)
ABOVE = np.array(
    [1.49741581, -0.86084295, -1.1890311, -2.08528021, 1.02316867, 0.74871567, -0.64930247]
)
OPEN = np.array(
    [
        1.74373458,
        1.25518137,
        0.43407159,
        -0.06558189,
        0.60340963,
        -0.06689687,
        0.99780138,
        0.00392079,
        0.55241193,
        -0.09603600,
        1.05629240,
        0.14207204,
        0.43183810,
        -0.09182097,
        1.04839839,
        0.08461063,
        0.44922986,
        -0.07182580,
        0.93446518,
        0.00985340,
        0.58304632,
    ]
)
GRIP = OPEN.copy()
GRIP[[2, 6, 10, 14, 18]] += [0.163, 0.128, 0.131, 0.131, 0.138]


def carry():
    # Elapsed ticks, long-arm centre x,y and wrist yaw in the gap frame.
    # The first bend clears the leading edge. The second swings the heel
    # around the book corner. Straighten only once the heel is past the gap.
    knots = np.array(
        [
            [0, *START, 0],
            [64, 55, -3, 0],
            [95, 18, -4, 9],
            [122, -10, -7, 22],
            [145, -36, -8, 34],
            [166, -58, -2, 43],
            [186, -85, 11, 46],
            [206, -110, 8, 44],
            [238, -142, 0, 20],
            [272, *GOAL, 0],
        ]
    )
    path = CubicSpline(knots[:, 0], knots[:, 1:], bc_type="clamped")
    x, y, yaw = path(np.arange(1, knots[-1, 0] + 1)).T
    return np.column_stack((x, y, np.full_like(x, 18), yaw))


def solve(robot, seed, pose):
    """Track a palm frame with the same local joint axes as Manipulation.shift."""
    x, y, z, yaw = pose
    goal = np.eye(4)
    goal[:3] = BASIS @ Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ PALM
    goal[:3, 3] += ORIGIN + BASIS @ [x, y, z] * 0.001
    links, axes, mount = robot.arms[1]
    chain = links.copy()
    delta = seed - robot.home[1, :7]
    chain[:, :3, :3] = links[:, :3, :3] @ Rotation.from_rotvec(axes * delta[:, None]).as_matrix()
    low, high = robot.bounds[1, :7].T - seed
    change = reach(chain, axes, mount, low, high, goal)
    require(change is not None, "Unreachable L-piece waypoint")
    return seed + change


def plan(robot):
    home = robot.home[1]
    arm = ABOVE
    commands = []

    def append(label, rows):
        for row in rows:
            commands.append((label, np.r_[robot.home[0], row]))

    def follow(label, poses, fingers):
        nonlocal arm
        for pose in poses:
            arm = solve(robot, arm, pose)
            append(label, [np.r_[arm, fingers]])

    def vertical(label, xy, start, end, ticks, fingers):
        poses = joint_spline(np.array([*xy, start, 0.0]), (ticks, [*xy, end, 0]))
        follow(label, poses, fingers)

    append("Settle", [home] * 30)
    append("Reach", joint_spline(home, (119, np.r_[arm, OPEN])))
    vertical("Lower", START, 95, 0, 55, OPEN)
    append("Grasp", joint_spline(np.r_[arm, OPEN], (41, np.r_[arm, GRIP])))
    append("Hold", [np.r_[arm, GRIP]] * 13)
    vertical("Lift low", START, 0, 18, 38, GRIP)
    path = carry()
    follow("Feed long arm", path[:64], GRIP)
    follow("Turn through gap", path[64:206], GRIP)
    follow("Straighten", path[206:], GRIP)
    vertical("Place", GOAL, 18, 0, 38, GRIP)
    append("Rest", [np.r_[arm, GRIP]] * 8)
    append("Release", joint_spline(np.r_[arm, GRIP], (39, np.r_[arm, OPEN])))
    withdraw = joint_spline(np.array([*GOAL, 0, 0.0]), (50, [*GOAL, 100, 10]))
    follow("Lift hand", withdraw, OPEN)
    clear = solve(robot, arm, [32, -12, 164, 17])
    append("Return", joint_spline(np.r_[arm, OPEN], (75, np.r_[clear, OPEN]), (145, home)))
    append("Settle", [home] * 30)
    q = np.stack([row for _, row in commands]).reshape(-1, 2, 28)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((low <= q) & (q <= high)), "Joint limit")
    require(np.max(np.abs(np.diff(q, axis=0))) * 60 < 2, "Joint speed")
    return commands
