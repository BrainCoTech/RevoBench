"""Two Cartesian approaches and a screw motion in the frame of the mouth (mm, degrees)."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..motion import joint_spline, reach
from .safety import require
from .verify_unscrew import CAP_BASE, HZ, ORIGIN, SUBSTEPS

PALMS = np.array(
    [
        [[0.99680171, -0.07991469, 0, -89], [0, 0, 1, -102], [-0.07991469, -0.99680171, 0, 7]],
        [
            [-0.02601607, -0.99867400, -0.04442306, 2.99617],
            [-0.37271162, -0.03154377, 0.92741093, -82.52690],
            [-0.92758246, 0.04068457, -0.37139676, 146.80049],
        ],
    ]
)
CLOSED = np.array(
    [
        [
            1.75003233,
            1.31188066,
            0.03544585,
            -0.05367476,
            1.01585846,
            -0.00429016,
            0.54551439,
            1.42594411,
            0.015,
            -0.01559780,
            0.75776689,
            1.28687161,
            0.015,
            -0.01540405,
            0.73667829,
            1.25543126,
            0.015,
            -0.00342304,
            0.61662236,
            1.17561871,
            0.015,
        ],
        [
            1.74850088,
            1.24328459,
            0.44680084,
            -0.01797633,
            0.63055306,
            -0.025,
            1.13780138,
            0.00392079,
            0.55241193,
            -0.0701253,
            1.12766069,
            0.18501999,
            0.50443555,
            -0.0766568,
            1.06855145,
            0.18504113,
            0.54516523,
            -0.12,
            1.07446518,
            0.0098534,
            0.58304632,
        ],
    ]
)
CLOSED[1, [2, 10, 14]] += [0.012, 0.004, 0.012]
OPEN = CLOSED.copy()
OPEN[0, 1:5] -= [0.16, 0.1, 0.12, 0.19]
OPEN[0, 6::4] -= 0.24
OPEN[0, 7::4] -= 0.2
OPEN[1, [2, 6, 10, 14, 18]] -= [0.18, 0.12, 0.17, 0.17, 0.12]
SEEDS = np.array(
    [
        [1.58736, -1.44559, -1.37902, -1.45961, -0.04299, -0.17325, -0.28077],
        [1.05693, -1.61776, -0.93383, -2.06728, 1.75884, 0.47714, -1.42063],
    ]
)


def solve(robot, side, seed, point):
    basis = Rotation.from_euler("z", point[3], degrees=True).as_matrix()
    goal = np.eye(4)
    goal[:3] = basis @ PALMS[side]
    goal[:3, 3] = ORIGIN + (goal[:3, 3] + point[:3]) * 0.001
    links, axes, mount = robot.arms[side]
    chain = links.copy()
    delta = seed - robot.home[side, :7]
    chain[:, :3, :3] = links[:, :3, :3] @ Rotation.from_rotvec(axes * delta[:, None]).as_matrix()
    low, high = robot.bounds[side, :7].T - seed
    change = reach(chain, axes, mount, low, high, goal)
    require(change is not None, f"Unreachable grasp waypoint {side}: {point} from {seed}")
    return seed + change


def plan(robot):
    commands = []
    rest = robot.home
    left = [-97, 0, 90, -27]
    wrap = [0, 0, 90, -27]
    # Approach just above the crown with a relaxed wrist. Finish aligning
    # the pinch while descending to the skirt.
    above = [0, 0, 236, 12]
    start = [0, 0, CAP_BASE, 8]
    end = [0, 0, CAP_BASE + 2.45, 64]
    clear = [0, 0, 242, 64]
    over = [155, 0, 242, 38]
    land = [155, 0, 0.12, 38]
    q = rest.copy()

    def move(label, ticks, target):
        for row in joint_spline(q, (ticks, target)):
            commands.append((label, row))
        q[:] = target

    def follow(side, label, origin, *via):
        for point in joint_spline(np.array(origin, float), *via):
            q[side, :7] = solve(robot, side, q[side, :7], point)
            commands.append((label, q.copy()))

    def fingers(side, label, ticks, posture):
        target = q.copy()
        target[side, 7:] = posture
        move(label, ticks, target)

    reach_pose = np.array(
        [np.r_[solve(robot, i, SEEDS[i], p), OPEN[i]] for i, p in enumerate((left, above))]
    )
    move("Ready", 18, rest)
    move("Reach", 112, reach_pose)
    follow(0, "Surround bottle", left, (46, wrap))
    fingers(0, "Steady bottle", 44, CLOSED[0])
    follow(1, "Lower hand", above, (40, start))
    fingers(1, "Grasp cap", 39, CLOSED[1])
    move("Hold", 12, q)
    follow(1, "Unscrew", start, (94, end))
    follow(1, "Lift clear", end, (44, clear))
    follow(1, "Transfer", clear, (65, over))
    follow(1, "Set down", over, (82, [155, 0, 18, 38]), (30, [155, 0, 3.5, 38]), (30, land))
    move("Rest cap", 10, q)
    # A full thumb extension beside a low lid would sweep the tabletop.
    fingers(1, "Release cap", 27, CLOSED[1] + 0.36 * (OPEN[1] - CLOSED[1]))
    follow(1, "Withdraw", land, (55, [155, 0, 117, 38]))
    fingers(0, "Release bottle", 36, OPEN[0])
    follow(0, "Withdraw", wrap, (46, left))
    move("Return", 118, rest)
    move("Settle", 132, rest)
    rows = np.stack([row for _, row in commands])
    # Lead the arm drives by their viscous time constants to keep the centre
    # of rotation on the bottle despite unequal wrist and shoulder damping.
    rows[:, :, :7] += (
        np.gradient(rows[:, :, :7], axis=0)
        * (HZ / SUBSTEPS)
        * (30 / np.array([600, 600, 600, 450, 450, 300, 300]))
    )
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((low <= rows) & (rows <= high)), "Joint limit")
    require(np.max(np.abs(np.diff(rows, axis=0))) * HZ / SUBSTEPS < 2, "Joint speed")
    return [(label, row) for (label, _), row in zip(commands, rows, strict=True)]
