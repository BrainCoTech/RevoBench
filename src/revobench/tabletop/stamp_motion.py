"""Overhand tripod grip on the wooden knob. Cartesian waypoints are in mm."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..motion import joint_spline, reach
from .safety import require
from .verify_stamp import BASIS, HZ, ORIGIN, START, SUBSTEPS, TARGETS

# The thumb opposes the middle and ring finger pads near the knob's equator.
# The other two fingers curl clear of the flared base.
ORIENTATION = np.array(
    [
        [-0.02601607, -0.99867400, -0.04442306],
        [-0.37271162, -0.03154377, 0.92741093],
        [-0.92758246, 0.04068457, -0.37139676],
    ]
)
PALM_MM = np.array([3.8415025778136878, -87.66372902691842, 207.95726548843086])
SEED = np.array(
    [1.52367388, -1.15088142, -1.26486176, -2.10074116, 1.36279604, 0.60301104, -0.84996288]
)
GRIP = np.array(
    [
        1.7288930474272834,
        1.25518137,
        0.5442808510546933,
        0.0053035349030665785,
        0.6513628058598826,
        -0.026896870000000003,
        1.13780138,
        0.00392079,
        0.55241193,
        -0.04085668663243071,
        0.9972073154879091,
        0.4532711980614906,
        0.49969784729556105,
        -0.17241655880160348,
        0.9918131783541648,
        0.38403361506009154,
        0.5033704275600671,
        -0.0968258,
        1.07446518,
        0.0098534,
        0.58304632,
    ]
)
OPEN = GRIP.copy()
OPEN[[2, 6, 10, 14, 18]] -= [0.19, 0.135, 0.19, 0.19, 0.135]


def solve(robot, seed, point, trim):
    goal = np.eye(4)
    goal[:3, :3] = BASIS @ trim @ ORIENTATION
    goal[:3, 3] = ORIGIN + BASIS @ (point + trim @ PALM_MM) * 0.001
    links, axes, mount = robot.arms[1]
    chain = links.copy()
    delta = seed - robot.home[1, :7]
    chain[:, :3, :3] = links[:, :3, :3] @ Rotation.from_rotvec(axes * delta[:, None]).as_matrix()
    low, high = robot.bounds[1, :7].T - seed
    change = reach(chain, axes, mount, low, high, goal)
    require(change is not None, "Unreachable stamp waypoint")
    return seed + change


def plan(robot):
    home = robot.home[1]
    top = np.array([0.0, 0.0, 80.0])
    point = top
    tilt = np.zeros(3)
    arm = solve(robot, SEED, top, np.eye(3))
    commands = []

    def append(label, rows):
        for row in rows:
            commands.append((label, np.r_[robot.home[0], row]))

    def follow(label, fingers, *waypoints, level=None):
        nonlocal arm, point, tilt
        path = joint_spline(point, *waypoints)
        # Trim the wrist about the sole during free travel to compensate for
        # deflection of the loaded finger pads after the first press.
        angles = np.broadcast_to(tilt, (len(path), 3))
        if level is not None:
            angles = joint_spline(tilt, (len(path), level))
        for waypoint, angle in zip(path, angles, strict=True):
            arm = solve(robot, arm, waypoint, Rotation.from_rotvec(angle, degrees=True).as_matrix())
            append(label, [np.r_[arm, fingers]])
        point = path[-1]
        tilt = angles[-1]

    append("Ready", [home] * 20)
    append("Reach", joint_spline(home, (100, np.r_[arm, OPEN])))
    follow("Lower hand", OPEN, (48, np.zeros(3)))
    append("Grasp handle", joint_spline(np.r_[arm, OPEN], (42, np.r_[arm, GRIP])))
    append("Hold", [np.r_[arm, GRIP]] * 10)
    follow("Lift stamp", GRIP, (44, [0, 0, 68]))
    # Feed forward the small deflection of the loaded silicone pads and arm.
    # Approach the last 8 mm separately to let the wrist settle before touch.
    offsets = ([0.45, 2.1], [-0.9, 3.5])
    for i, (target, correction) in enumerate(zip(TARGETS, offsets, strict=True), 1):
        press = np.r_[START[1, :2] + target + correction, 22.0]
        over = press + [0, 0, 46]
        follow(f"Align {i}", GRIP, (54 if i == 1 else 46, over), level=None if i == 1 else [0.6, 0.2, 0])
        follow(f"Lower {i}", GRIP, (35, press + [0, 0, 8]))
        follow(f"Press {i}", GRIP, (25, press))
        append(f"Dwell {i}", [np.r_[arm, GRIP]] * 21)
        follow(f"Lift {i}", GRIP, (16, press + [0, 0, 9]), (32, over))

    rest = np.array([-1.4, 3.9, 0.0])
    follow("Return stamp", GRIP, (76, rest + [0, 0, 68]), level=np.zeros(3))
    follow("Lower stamp", GRIP, (44, rest + [0, 0, 8]))
    follow("Set down", GRIP, (25, rest))
    append("Rest", [np.r_[arm, GRIP]] * 10)
    append("Release", joint_spline(np.r_[arm, GRIP], (44, np.r_[arm, OPEN])))
    follow("Withdraw", OPEN, (52, top))
    append("Return home", joint_spline(np.r_[arm, OPEN], (102, home)))
    append("Settle", [home] * 127)

    q = np.stack([row for _, row in commands]).reshape(-1, 2, 28)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((low <= q) & (q <= high)), "Joint limit")
    require(np.max(np.abs(np.diff(q, axis=0))) * HZ / SUBSTEPS < 2, "Joint speed")
    return commands
