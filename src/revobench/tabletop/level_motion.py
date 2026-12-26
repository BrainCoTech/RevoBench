"""Symmetric rim pinch and level carry with a fixed wrist-roll branch.

Palm positions are in millimetres relative to the desktop. Only joint angles
(in radians) are sent to the two arms and two hands, once per 60 Hz tick.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from ..motion import forward, joint_spline
from .safety import require
from .verify_level import DESK, START

# fmt: off
APPROACH = [0.82473484, -0.39292726, -0.95738687, -1.98638297, -1.10010851, 0.46005567, 1.01333354]
WITHDRAW = [0.79075888, -0.73343594, -1.1814644, -1.66795254, -1.01143236, 0.73529027, 0.85971957]
PALM = np.array([
    [0.9688087109677558, -0.0970928884456689, -0.22799704508232538, -165.31273487776477],
    [-0.05903289741913807, -0.9839856834666116, 0.16818826283378321, -8.941406422027137],
    [-0.24067571247489133, -0.14948292794169213, -0.9590255761337556, 187.74793507480325],
    [0.0, 0.0, 0.0, 1.0],
])
OPEN = np.array([
    1.9095998208486695, 1.3477034627886422, 1.0986837112490804, -0.08338541866923099, -0.13992553563792495,
    -0.12905966645552672, 0.4488709457806076, 0.585574715828446, 0.546697236919578,
    -0.1428986338158207, 0.7254464356505481, 0.43444832620553747, 0.7270634241442975,
    -0.2994678949481813, 0.7157943386584819, 0.4190161355392431, 0.6734517734094861,
    -0.2793283492604887, 0.6051199065626495, 0.3449017775782843, 0.7177450550967259,
])
# Closure of thumb, index, middle, ring and little finger respectively.
PINCH = OPEN + [
    0.0, 0.05, 0.185, 0.072, 0.035,
    0.0, 0.054, 0.02, 0.015,
    0.0, 0.0268, 0.006, 0.155,
    0.0, 0.0294, 0.008, 0.135,
    0.0, 0.061, 0.02, 0.015,
]
# fmt: on

START_Y = START[0, 1]
END_Y = START_Y + 215
HEIGHT = 54
# A small pitch correction counteracts the unequal loads fore and aft of
# the rim. The hands unload the last 1.6 mm as the feet meet the desktop.
PITCH_DEG = 0.82
UNLOAD_MM = 1.6


def solve(robot, side, goal):
    """Hold joint 7 at a constant roll and solve the other six axes for the palm."""
    links, axes, mount = robot.arms[side]
    q = np.array([0.4, -0.78, 0.03, -1.9, -2.52, 0.4, 1.545])
    for _ in range(22):
        chain = forward(links, axes, q - robot.home[side, :7])
        tip = chain[-1] @ mount
        turn = Rotation.from_matrix(goal[:3, :3] @ tip[:3, :3].T).as_rotvec()
        error = np.r_[goal[:3, 3] - tip[:3, 3], turn]
        if np.linalg.norm(error) < 1e-9:
            return q
        z = chain[:6, :3, 2] * axes[:6, 2:3]
        jac = np.c_[np.cross(z, tip[:3, 3] - chain[:6, :3, 3]), z].T
        q[:6] += np.clip(np.linalg.solve(jac, error), -0.3, 0.3)
    raise RuntimeError("Unreachable rim pose")


def ramp(n):
    return joint_spline([0.0], (n, [1.0]))[:, 0]


def arm_path(robot, side):
    sign = 1 if side else -1
    palm = PALM if not side else np.diag([-1, 1, 1, 1]) @ PALM @ np.diag([1, -1, 1, 1])
    home = robot.home[side]
    # Follow the scan's unequal lip thickness. Ease the distal middle pad
    # on each side and reduce the left little finger load near the rolled edge.
    pinch = PINCH.copy()
    pinch[[10, 12, 18]] += [0.001, -0.010, 0] if side else [0.009, -0.170, -0.010]

    def pose(y, z, *, out=0, pitch=0, fingers=OPEN):
        # Rotate both palms about a common centre, not about their individual wrists.
        frame = np.eye(4)
        frame[:3, :3] = Rotation.from_euler("x", pitch, degrees=True).as_matrix()
        frame[:3, 3] = [sign * out, y, z]
        goal = frame @ palm
        goal[:3, 3] = goal[:3, 3] * 0.001 + DESK
        return np.r_[solve(robot, side, goal), fingers]

    def approach(y, bend):
        above = pose(y, 32, out=54)
        reach = joint_spline(home, (89, np.r_[bend, OPEN]), (79, above))
        descend = [pose(y, (1 - u) * 32, out=54) for u in ramp(32)]
        insert = [pose(y, 0, out=54 - 54 * u) for u in ramp(40)]
        return np.vstack([reach, descend, insert])

    entry = approach(START_Y, APPROACH)
    exit_path = approach(END_Y, WITHDRAW)
    close = joint_spline(entry[-1], (38, np.r_[entry[-1, :7], pinch]))
    lift = [pose(START_Y, u * HEIGHT, pitch=u * PITCH_DEG, fingers=pinch) for u in ramp(60)]
    carry = [
        pose(START_Y + u * (END_Y - START_Y), HEIGHT, pitch=PITCH_DEG, fingers=pinch)
        for u in ramp(155)
    ]
    lower = [
        pose(END_Y, u * HEIGHT + UNLOAD_MM * (1 - u), pitch=u * PITCH_DEG, fingers=pinch)
        for u in 1 - ramp(75)
    ]
    release = joint_spline(lower[-1], (52, exit_path[-1]))
    return [
        ("Approach", entry[:200]),
        ("Slide fingers under rim", entry[200:]),
        ("Pinch rim", np.vstack([close, np.tile(close[-1], (12, 1))])),
        ("Lift", lift),
        ("Carry level", carry),
        ("Lower", np.vstack([lower, np.tile(lower[-1], (10, 1))])),
        ("Release", release),
        ("Withdraw", exit_path[::-1]),
        ("Settle", np.tile(home, (150, 1))),
    ]


def plan(robot):
    left, right = (arm_path(robot, s) for s in range(2))
    labels = [name for name, rows in left for _ in rows]
    commands = np.stack([np.vstack([rows for _, rows in arm]) for arm in (left, right)], axis=1)
    require(
        (commands >= robot.bounds[:, :, 0]).all()
        and (commands <= robot.bounds[:, :, 1]).all()
        and np.abs(np.diff(commands, axis=0)).max() * 60 < 2,
        "Unsafe joint trajectory",
    )
    return list(zip(labels, commands.reshape(-1, 56), strict=True))
