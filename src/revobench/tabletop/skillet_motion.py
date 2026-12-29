"""Overhand handle grasp with a second hand cupping the lower curved wall."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..motion import joint_spline, reach
from .safety import require
from .verify_skillet import DESK, START, START_YAW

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
# Redundant arm IK seeds at the two ends of the diagonal carry. Keep each
# elbow on the same branch while passing the skillet across the body.
SEEDS = np.array(
    [
        [
            [1.61, -1.93, -1.55, -1.65, 2.24, 0.90, -1.40],
            [0.55, -1.70, -1.27, -0.82, 1.91, 0.96, -1.35],
        ],
        [
            [1.98, -1.37, -1.19, -2.14, 2.01, 0.86, -1.18],
            [0.82, -1.80, -1.17, -1.29, 1.95, 0.91, -1.18],
        ],
    ]
)
MCP = [2, 6, 10, 14, 18]
GRASP = CLOSED.copy()
GRASP[:, MCP] += [[0.319, 0.173, 0.161, 0.168, 0.184], [0.209, 0.070, 0.090, 0.113, 0.122]]
# Seat the thumb against the inner lip and wrap the little finger around
# the outside curve before taking the weight of the pan.
GRASP[0, [3, 4, 7, 11, 15, 19]] += [0.012, -0.10, 0.05, 0.05, 0.05, 0.11]
OPEN = CLOSED.copy()
OPEN[:, MCP] -= [[0.13, 0.14, 0.14, 0.14, 0.14], [0.12, 0.10, 0.10, 0.10, 0.10]]


def pose(robot, u, z, fingers, load=0, offset=(0, 0)):
    """Solve both wrists along the worktop path, in mm relative to the skillet."""
    # The left fingers span the restored arc. The right web faces the bowl.
    goals = PALMS.copy()
    for i, yaw in enumerate((35, START_YAW)):
        goals[i, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ goals[i, :3]
    # Compensate for unequal pad and wrist deflection as the load shifts.
    angles = load * np.array([-5.5 - 2 * u, 5.1 + 2 * u, 0])
    goals[:, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix() @ goals[:, :3]
    xy = (1 - u) * START[0, :2] + u * START[2, :2] + offset
    goals[:, :2, 3] += xy
    goals[:, 2, 3] += z
    goals[:, 2, 3] += [3.2, -2.0]
    goals[:, :3, 3] = DESK + goals[:, :3, 3] * 0.001
    q = []
    for i, (links, axes, mount) in enumerate(robot.arms):
        arm = links.copy()
        base = (1 - u) * SEEDS[i, 0] + u * SEEDS[i, 1]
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
    # Arc over the trivet, then approach the wall almost vertically.
    edge = pose(robot, 0, 66, OPEN, offset=(-15, 35))
    approach = joint_spline(robot.home.ravel(), (166, edge.ravel()))
    t = ramp(166)
    approach[:, 0] -= 0.11 * 4 * t * (1 - t)
    add("Reach", approach)
    add(
        "Descend",
        [pose(robot, 0, 11 + 55 * t, OPEN, offset=(-15 * t * t, 35 * t * t)) for t in 1 - ramp(60)],
    )
    pause("Align", 10)
    pre = CLOSED.copy()
    pre[0, MCP] -= [0.122, 0.038, 0.038, 0.038, 0.038]
    pre[1, MCP] += [0.085, 0.032, 0.032, 0.03, 0.026]
    move("Close", 28, pose(robot, 0, [6, 3], pre))
    clamp = GRASP.copy()
    clamp[0, [2, 14]] += [0.044, -0.024]
    move("Clamp", 55, pose(robot, 0, 2, clamp))
    pause("Grip", 12)
    firm = GRASP.copy()
    firm[:, MCP] += [[0.095, 0.027, 0.026, 0.026, 0.012], [0.027, 0.018, 0.009, 0.009, 0.009]]
    add(
        "Lift",
        [
            pose(robot, 0, 2 + 41 * u, clamp + (firm - clamp) * u, min(1, u / 0.61))
            for u in ramp(60)
        ],
    )
    add("Transfer", [pose(robot, u, 43, firm, 1) for u in ramp(108)])
    add("Lower", [pose(robot, 1, 43 - 10 * u, firm, 1) for u in ramp(29)])
    pause("Seat", 8)
    loose = OPEN.copy()
    loose[0, 2] -= 0.21
    loose[1, 2] -= 0.07
    move("Release", 65, pose(robot, 1, 33, loose, 1))
    move("Clear", 60, pose(robot, 1, 78, OPEN))
    # Keep the open right fingers above the projecting handle during return.
    retreat = joint_spline(rows[-1][1], (166, robot.home.ravel()))
    t = ramp(166)
    retreat[:, 28] -= 0.21 * 4 * t * (1 - t)
    retreat[:, 31] -= 0.22 * 4 * t * (1 - t)
    add("Withdraw", retreat)
    pause("Settle", 145)
    q = np.stack([q for _, q in rows]).reshape(-1, 2, 28)
    require(
        np.all(q >= robot.bounds[:, :, 0]) and np.all(q <= robot.bounds[:, :, 1]), "Joint limits"
    )
    require(np.abs(np.diff(q, axis=0)).max() * 60 < 2, "Joint speed")
    return rows
