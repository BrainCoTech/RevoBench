"""Overhand handle grasp with a second hand cupping the lower curved wall."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from ..motion import joint_spline, reach
from .safety import require
from .verify_skillet import DESK, START

# Palm frames relative to the skillet centre (translations in mm). The
# 21 finger joints and seven arm joints below are in radians, left first.
PALMS = np.array(
    [
        [
            [0.23588864, -0.966964121, -0.096627832, -29.898229499],
            [-0.791184343, -0.248834637, 0.558666858, 90.200740917],
            [-0.564255159, -0.055332738, -0.823744137, 192.182246885],
            [0.0, 0.0, 0.0, 1.0],
        ],
        [
            [0.029169391, -0.988921343, 0.145546297, 217.203565195],
            [-0.462980873, 0.115680917, 0.878787026, -102.406916562],
            [-0.885888174, -0.093018834, -0.454477325, 195.447883515],
            [0.0, 0.0, 0.0, 1.0],
        ],
    ]
)
CLOSED = np.array(
    [
        [
            1.776592708,
            1.41195374,
            0.58092118,
            0.992689081,
            0.213651987,
            -0.060107035,
            0.718636476,
            0.27702466,
            0.418891627,
            -0.099113026,
            0.521551724,
            0.851890011,
            0.152752988,
            -0.119571965,
            0.539178532,
            0.702399347,
            0.297992813,
            -0.130495942,
            0.70949,
            0.178334227,
            0.489275921,
        ],
        [
            1.657736107,
            1.417700021,
            0.424801493,
            0.258982168,
            0.775087065,
            0.038090046,
            0.769521918,
            0.557605679,
            0.68125945,
            -0.02012563,
            0.776350039,
            0.861644898,
            0.425726606,
            -0.079825021,
            0.772049857,
            0.742335673,
            0.561468315,
            -0.107459483,
            0.733244391,
            0.42977177,
            0.814968233,
        ],
    ]
)
# IK seeds at the start and finish, each at table and approach heights.
SEEDS = np.array(
    [
        [
            [
                [
                    0.958834462,
                    -1.290041251,
                    -0.885737562,
                    -1.458681349,
                    1.155585888,
                    0.867295706,
                    -1.233586174,
                ],
                [
                    1.622295955,
                    -1.378296827,
                    -0.77722492,
                    -2.061800711,
                    2.002613764,
                    0.836750977,
                    -1.081202685,
                ],
            ],
            [
                [
                    0.785537573,
                    -1.225059279,
                    -0.847029379,
                    -1.585583873,
                    1.255722437,
                    0.922028829,
                    -1.560799922,
                ],
                [
                    1.570519312,
                    -1.537158365,
                    -0.826794122,
                    -2.241719512,
                    2.24061839,
                    0.586803197,
                    -1.387262994,
                ],
            ],
        ],
        [
            [
                [
                    0.800181091,
                    -1.890669754,
                    -0.819629595,
                    -0.90613045,
                    1.318200726,
                    1.037199881,
                    -1.07554863,
                ],
                [
                    1.984141344,
                    -0.741079713,
                    -1.354009029,
                    -2.278059533,
                    1.081541622,
                    0.741795847,
                    -0.552056494,
                ],
            ],
            [
                [
                    0.688761692,
                    -1.875265943,
                    -0.825697883,
                    -1.070119704,
                    1.629844745,
                    1.037199881,
                    -1.534964845,
                ],
                [
                    1.923886082,
                    -0.716858111,
                    -1.540599129,
                    -2.487436943,
                    1.147415735,
                    0.725307998,
                    -0.931222447,
                ],
            ],
        ],
    ]
)
# Keep the redundant left elbow on the same solution branch during travel.
GUIDE = CubicSpline(
    [0, 0.25, 0.5, 0.75, 1],
    [
        [0.663, -1.32, -0.68, -1.284, 1.21, 0.92, -1.53],
        [0.59, -1.43, -0.58, -1.185, 1.17, 1.0, -1.54],
        [0.60, -1.61, -0.64, -1.04, 1.32, 1.0, -1.53],
        [0.57, -1.82, -0.71, -0.82, 1.37, 1.0, -1.47],
        [0.46, -2.06, -0.83, -0.44, 1.28, 1.0, -1.22],
    ],
)
MCP = [2, 6, 10, 14, 18]
GRASP = CLOSED.copy()
GRASP[:, MCP] += [[0.319, 0.173, 0.161, 0.168, 0.184], [0.209, 0.070, 0.090, 0.113, 0.122]]
GRASP[0, [3, 7, 11, 15, 19]] += [0.012, 0.05, 0.05, 0.05, 0.05]
OPEN = CLOSED.copy()
OPEN[:, MCP] -= [[0.13, 0.14, 0.14, 0.14, 0.14], [0.12, 0.10, 0.10, 0.10, 0.10]]


def pose(robot, u, z, fingers=GRASP, angle=(0, 0, 0)):
    """Solve both palms at horizontal progress u and wrist lift z (mm)."""
    pivots = (1 - u) * SEEDS[0] + u * SEEDS[1]
    seeds = pivots[0] + (pivots[1] - pivots[0]) * z / 92
    seeds[0] += (
        (1 - u) * (-angle[0] / 8.5) * np.array([-0.038, 0.015, 0.068, 0, -0.070, 0.032, 0.064])
    )
    seeds[0] += u * np.array([0.031, -0.034, -0.06, 0, 0.11, -0.045, -0.052])
    seeds[0] += (-angle[0] / 8.5) * (GUIDE(u) - seeds[0])
    goals = PALMS.copy()
    goals[:, :3] = Rotation.from_euler("xyz", angle, degrees=True).as_matrix() @ goals[:, :3]
    goals[:, :3, 3] += [*(START[0, :2] + u * (START[2, :2] - START[0, :2])), z]
    goals[0, 2, 3] += 5.9
    goals[1, 2, 3] -= 2.0
    goals[:, :3, 3] = DESK + goals[:, :3, 3] * 0.001
    q = []
    for i, (links, axes, mount) in enumerate(robot.arms):
        arm = links.copy()
        base = seeds[i]
        arm[:, :3, :3] = (
            links[:, :3, :3]
            @ Rotation.from_rotvec(axes * (base - robot.home[i, :7])[:, None]).as_matrix()
        )
        lo, hi = robot.bounds[i, :7].T - base
        dq = reach(arm, axes, mount, lo, hi, goals[i])
        require(dq is not None, f"Unreachable palm {i} at {u}, {z}")
        q.append(np.r_[base + dq, fingers[i]])
    return np.stack(q)


def ramp(ticks):
    return joint_spline([0.0], (ticks, [1.0]))[:, 0]


def plan(robot):
    rows = []

    def add(label, commands):
        rows.extend((label, q.ravel()) for q in commands)

    def move(label, n, q):
        add(label, joint_spline(rows[-1][1], (n, q.ravel())))

    def pause(label, n):
        add(label, [rows[-1][1]] * n)

    add("Reach", [robot.home])

    def reach_path(u, n):
        end = pose(robot, u, 81 + 10 * u, OPEN)
        a = ramp(n)[:, None, None]
        path = robot.home + a * (end - robot.home)
        path[:, 1 - u, :7] += 4 * a[:, 0] * (1 - a[:, 0]) * np.array([-0.21, 0, 0, -0.265, 0, 0, 0])
        return path

    add("Reach", reach_path(0, 165))
    add("Descend", [pose(robot, 0, 11 + (1 - u) * 70, OPEN) for u in ramp(52)])
    pause("Align", 10)
    pre = CLOSED.copy()
    pre[0, MCP] -= [0.122, 0.038, 0.038, 0.038, 0.038]
    pre[1, MCP] += [0.085, 0.032, 0.032, 0.03, 0.026]
    move("Close", 28, pose(robot, 0, 3, pre))
    move("Clamp", 40, pose(robot, 0, 2))
    pause("Grip", 12)
    firm = GRASP.copy()
    firm[:, MCP] += [[0.065, 0.027, 0.026, 0.026, 0.027], [0.027, 0.018, 0.009, 0.009, 0.009]]

    # Counter the unequal deflection of the pads under load by adjusting
    # the commanded palm frames. Only the robot joint drives are actuated.
    def lift(u):
        v = min(1, u / 0.59)
        return pose(
            robot, 0, 2 + u * 51, GRASP + (firm - GRASP) * u, angle=np.array([-8.5, 7.0, 0]) * v
        )

    add("Lift", [lift(u) for u in ramp(60)])
    add("Transfer", [pose(robot, u, 53, firm, angle=[-8.5, 7.0, 0]) for u in ramp(142)])
    add("Lower", [pose(robot, 1, 53 - 11.7 * u, firm, angle=[-8.5, 7.0, 0]) for u in ramp(65)])
    pause("Seat", 8)
    loose = OPEN.copy()
    loose[0, 2] -= 0.21
    loose[1, 2] -= 0.07
    move("Release", 48, pose(robot, 1, 41.3, loose, [-8.5, 7.0, 0]))
    move("Clear", 60, pose(robot, 1, 91, OPEN))
    add("Withdraw", reach_path(1, 130)[::-1])
    pause("Settle", 145)
    q = np.stack([q for _, q in rows]).reshape(-1, 2, 28)
    require(
        np.all(q >= robot.bounds[:, :, 0]) and np.all(q <= robot.bounds[:, :, 1]), "Joint limits"
    )
    require(np.abs(np.diff(q, axis=0)).max() * 60 < 2, "Joint speed")
    return rows
