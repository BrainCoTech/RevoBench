"""Oppose the thumb with the middle and ring fingertips inside the rolled rims."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..motion import joint_spline, reach
from .safety import require
from .verify_can_pyramid import HZ, RADIUS, START, SUBSTEPS, TABLE

# Right palm in the can frame at first pad contact. Mirror about the sagittal
# plane for the left hand. The recessed cap faces are perpendicular to Y.
PALM = np.array(
    [
        [0.01791895, -0.99433463, -0.10477388, 0.00897039],
        [-0.44428100, -0.10179547, 0.89008543, -0.07590520],
        [-0.89570828, 0.03059964, -0.44358804, 0.13165859],
        [0, 0, 0, 1],
    ]
)
SEED = np.array([1.50, -1.17, -1.28, -2.10, 1.35, 0.58, -0.84])
CONTACT = np.array(
    [
        1.69727425,
        1.32430243,
        -0.08148311,
        0.42983594,
        0.69917430,
        -0.12740015,
        0.46733881,
        0.08917915,
        0.89214516,
        -0.13127284,
        0.43730874,
        0.77056198,
        0.48428109,
        -0.10837925,
        0.46668788,
        0.66372893,
        0.55527035,
        -0.08749180,
        0.47418846,
        0.08404063,
        0.87592065,
    ]
)
CONTACT[[6, 18]] -= 0.065
OPEN = CONTACT.copy()
OPEN[[3, 10, 14]] -= [0.248, 0.158, 0.158]
GRIP = CONTACT.copy()
GRIP[[2, 10, 14]] += [0.078, 0.037, 0.037]


def solve(robot, side, seed, xyz):
    links, axes, mount = robot.arms[side]
    chain = links.copy()
    delta = seed - robot.home[side, :7]
    chain[:, :3, :3] = links[:, :3, :3] @ Rotation.from_rotvec(axes * delta[:, None]).as_matrix()
    low, high = robot.bounds[side, :7].T - seed
    goal = PALM.copy()
    if side == 0:
        goal = np.diag([-1, 1, 1, 1]) @ goal @ np.diag([1, -1, 1, 1])
    goal[:3, 3] += (np.array(xyz) + [0, 0, TABLE + RADIUS]) * 0.001
    change = reach(chain, axes, mount, low, high, goal)
    require(change is not None, "Unreachable can waypoint")
    return seed + change


def sequence(robot, side):
    home = robot.home[side]
    poses = [home] * (10 if side == 0 else 237)
    labels = ["Ready"] * len(poses)
    arm = SEED

    def add(label, rows):
        poses.extend(rows)
        labels.extend([label] * len(rows))

    def move(label, ticks, goal):
        add(label, joint_spline(poses[-1], (ticks, goal)))

    def follow(label, fingers, start, *goals):
        nonlocal arm
        for point in joint_spline(np.array(start, float), *goals):
            arm = solve(robot, side, arm, point)
            add(label, [np.r_[arm, fingers]])

    for i in [1, 2] if side else [0]:
        x, y = START[i]
        name = ("left", "right", "top")[i]
        tx, ty, tz = [(-40, 480, 1.6), (40, 480, 1.6), (0, 480, 56.0)][i]
        above = [x, y, 84]
        pick = [x, y, 0]
        rest = [tx, ty, tz]
        arm = solve(robot, side, arm, above)
        move("Reach " + name, 102 if i != 2 else 78, np.r_[arm, OPEN])
        follow("Lower " + name, OPEN, above, (43, pick))
        move("Grasp " + name, 35, np.r_[arm, GRIP])
        add("Grasp " + name, [poses[-1]] * 9)
        high = 104 if i == 2 else 62
        follow("Lift " + name, GRIP, pick, (43, [x, y, high]))
        follow("Carry " + name, GRIP, [x, y, high], (88 if i == 2 else 59, [tx, ty, high]))
        follow("Place " + name, GRIP, [tx, ty, high], (34, [tx, ty, tz + 11]), (33, rest))
        add("Place " + name, [poses[-1]] * 6)
        move("Release " + name, 37, np.r_[arm, OPEN])
        follow("Clear " + name, OPEN, rest, (47, [tx, ty, tz + 92]))
    move("Withdraw", 114, home)
    return poses, labels


def plan(robot):
    left, right = (sequence(robot, side) for side in range(2))
    ticks = len(right[0]) + 190
    for poses, labels in (left, right):
        labels.extend(["Settle"] * (ticks - len(poses)))
        poses.extend([poses[-1]] * (ticks - len(poses)))
    q = np.stack((left[0], right[0]), axis=1)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((low <= q) & (q <= high)), "Joint limit")
    require(np.max(np.abs(np.diff(q, axis=0))) * HZ / SUBSTEPS < 2, "Joint speed")
    # The reaches overlap. Switch the status line as the right fingers close.
    labels = left[1][:404] + right[1][404:]
    return list(zip(labels, q.reshape(-1, 56), strict=True))
