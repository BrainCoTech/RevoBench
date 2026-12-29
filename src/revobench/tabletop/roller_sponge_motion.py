"""Mirrored overhand grasp and Cartesian trajectories for a single solid pin."""

import numpy as np

from ..motion import joint_spline
from .safety import require
from .verify_roller_sponge import HEIGHT, PARK

# IK at the desk, followed by thumb and four fingers in Public joint order.
# The pads oppose just below the equator to carry the pin. The lighter rolling
# grasp moves the contacts up to the sides of the supported pin.
# fmt: off
HOLD = np.array([
    1.62586698, -1.16480373, -0.74556107, -1.98593310, 1.35112379, 0.90066714, -0.45514776,
    1.65145166, 1.25728812, 0.37073598, 0.26942778, 0.92768287,
    -0.07159446, 0.78134202, 0.57000707, 0.53161466,
    -0.06423863, 0.78275823, 0.79057833, 0.49737865,
    -0.04077469, 0.77607126, 0.65351821, 0.68163279,
    -0.00651399, 0.70955782, 0.50050821, 0.66727041,
])
ROLL = np.array([
    1.63089699, 1.21041643, 0.23285988, 0.78887560, 0.19482731,
    -0.07301671, 0.75503825, 0.58833111, 0.55482353,
    -0.06604545, 0.72218874, 0.87463828, 0.50758326,
    -0.04000459, 0.70836295, 0.76159635, 0.65065266,
    0.00119061, 0.68712662, 0.51308552, 0.68941008,
])
# fmt: on
MCP = [9, 13, 17, 21, 25]


def plan(robot):
    grip = np.tile(HOLD, (2, 1))
    opened = grip.copy()
    opened[:, MCP] -= [0.080, 0.103, 0.103, 0.103, 0.103]
    grip[:, MCP] += [0.054, 0.017, 0.017, 0.017, 0.017]
    above = robot.shift(opened, [0, 0, 0.065])
    poses = []

    def add(label, rows):
        poses.extend((label, q) for q in rows)

    def pause(label, ticks):
        add(label, [poses[-1][1]] * ticks)

    def move(label, ticks, goal):
        add(label, joint_spline(poses[-1][1], (ticks, goal)))

    def shift(label, ticks, y, z):
        last = 0
        for t in np.arange(1, ticks + 1) / ticks:
            u = t**3 * (10 + t * (6 * t - 15))
            q = robot.shift(poses[-1][1], np.array([0, y, z]) * ((u - last) / 1000))
            poses.append((label, q))
            last = u

    near = -48
    far = 44
    add("Reach", [robot.home] * 8)
    move("Reach", 96, above)
    shift("Lower", 50, 0, -60)
    pause("Lower", 10)
    grip = robot.shift(grip, [0, 0, 0.001])
    move("Grasp", 36, grip)
    pause("Grasp", 18)
    shift("Lift", 38, 0, 47)
    shift("Align", 36, near - PARK, 0)
    shift("Lower onto sponge", 42, 0, HEIGHT - 47)
    carry = poses[-1][1]
    rest = carry.copy()
    rest[:, MCP] -= [0.058, 0.026, 0.026, 0.026, 0.026]
    move("Load", 24, rest)
    # Follow the settling strip tops while the barrel takes the load.
    roll = robot.shift(carry, [0, 0, 0.001])
    roll[:, 7:] = ROLL
    roll[:, MCP] += [0.026, 0.009, 0.009, 0.009, 0.009]
    move("Adjust", 45, roll)
    pause("Load", 30)
    shift("Roll forward", 108, far - near, 0)
    pause("Reverse", 10)
    shift("Roll back", 108, near - far, 0)
    pause("Hold", 16)
    # Close below the handle equator while the near strips are still loaded.
    cup = robot.shift(carry, [0, 0, -0.005])
    move("Cup", 45, robot.shift(rest, [0, 0, -0.005]))
    move("Grasp", 24, cup)
    shift("Lift clear", 42, 0, 52 - HEIGHT)
    shift("Return to desk", 36, PARK - near, 0)
    shift("Set down", 52, 0, -47)
    pause("Set down", 16)
    loose = grip.copy()
    loose[:, MCP] -= [0.062, 0.023, 0.023, 0.023, 0.023]
    move("Unload", 28, loose)
    pause("Unload", 20)
    free = loose.copy()
    free[:, MCP] -= [0.030, 0.021, 0.021, 0.021, 0.021]
    move("Release", 42, free)
    pause("Release", 16)
    move("Open", 28, robot.shift(opened, [0, 0, 0.005]))
    move("Clear", 41, above)
    move("Withdraw", 96, robot.home)
    pause("Settle", 37)
    q = np.stack([pose for _, pose in poses])
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((low <= q) & (q <= high)), "Joint limit")
    require(np.max(np.abs(np.diff(q, axis=0))) * 60 <= 2, "Joint speed")
    return poses
