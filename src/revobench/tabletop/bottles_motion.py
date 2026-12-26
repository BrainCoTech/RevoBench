"""A single overhand reach, closure and release. Distances in the grasp frame are mm."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..motion import joint_spline, reach
from .safety import require
from .verify_bottles import BASIS, GOAL, HZ, ORIGIN, SUBSTEPS

# Hand base relative to the table between the bottles. The thumb presses the
# flat perfume face. Middle and ring straddle the pump's convex front wall.
PALM = np.array(
    [
        [-0.02601607, -0.99867400, -0.04442306, 0.00299617],
        [-0.37271162, -0.03154377, 0.92741093, -0.08252690],
        [-0.92758246, 0.04068457, -0.37139676, 0.15780049],
    ]
)
ABOVE = np.array(
    [
        1.52367388,
        -1.15088142,
        -1.26486176,
        -2.10074116,
        1.36279604,
        0.60301104,
        -0.84996288,
    ]
)
GRIP = np.array(
    [
        1.74373458,
        1.25518137,
        0.41853159,
        -0.06558189,
        0.60340963,
        -0.07489687,
        1.13780138,
        0.00392079,
        0.55241193,
        -0.10103600,
        0.91429240,
        0.43187204,
        0.49703810,
        -0.08882097,
        0.90539839,
        0.37441063,
        0.51442986,
        -0.04682580,
        1.07446518,
        0.00985340,
        0.58304632,
    ]
)
OPEN = GRIP.copy()
OPEN[[2, 6, 10, 14, 18]] -= [0.185, 0.135, 0.19, 0.19, 0.135]


def solve(robot, seed, offset):
    goal = np.eye(4)
    goal[:3] = BASIS @ PALM
    goal[:3, 3] += ORIGIN + BASIS @ offset * 0.001
    links, axes, mount = robot.arms[1]
    chain = links.copy()
    delta = seed - robot.home[1, :7]
    chain[:, :3, :3] = links[:, :3, :3] @ Rotation.from_rotvec(axes * delta[:, None]).as_matrix()
    low, high = robot.bounds[1, :7].T - seed
    change = reach(chain, axes, mount, low, high, goal)
    require(change is not None, "Unreachable bottle waypoint")
    return seed + change


def plan(robot):
    home = robot.home[1]
    commands = []

    def append(label, rows):
        for row in rows:
            commands.append((label, np.r_[robot.home[0], row]))

    arm = ABOVE

    def follow(label, fingers, start, *waypoints):
        nonlocal arm
        for point in joint_spline(np.array(start, float), *waypoints):
            arm = solve(robot, arm, point)
            append(label, [np.r_[arm, fingers]])

    top = [0, 0, 96]
    start = [0, 0, 0]
    raised = [0, 0, 71]
    over = [GOAL, 0, 71]
    rest = [GOAL, 0, 3.5]
    append("Ready", [home] * 20)
    append("Reach", joint_spline(home, (104, np.r_[arm, OPEN])))
    follow("Lower hand", OPEN, top, (54, start))
    append("Grasp pair", joint_spline(np.r_[arm, OPEN], (48, np.r_[arm, GRIP])))
    append("Hold", [np.r_[arm, GRIP]] * 10)
    follow("Lift pair", GRIP, start, (44, raised))
    follow("Carry", GRIP, raised, (86, over))
    follow("Place on plate", GRIP, over, (45, [GOAL, 0, 11]), (32, rest))
    append("Rest", [np.r_[arm, GRIP]] * 8)
    append("Release", joint_spline(np.r_[arm, GRIP], (46, np.r_[arm, OPEN])))
    follow("Lift hand", OPEN, rest, (54, [GOAL, 0, 105]))
    clear = solve(robot, arm, [-75, 0, 137])
    append("Return", joint_spline(np.r_[arm, OPEN], (60, np.r_[clear, OPEN]), (120, home)))
    append("Settle", [home] * 126)

    q = np.stack([row for _, row in commands]).reshape(-1, 2, 28)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((low <= q) & (q <= high)), "Joint limit")
    require(np.max(np.abs(np.diff(q, axis=0))) * HZ / SUBSTEPS < 2, "Joint speed")
    return commands
