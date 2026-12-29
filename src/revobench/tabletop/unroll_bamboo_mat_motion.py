"""Push the crown twice, lifting both hands clear of the roll between strokes."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from ..motion import joint_spline
from .safety import require
from .verify_unroll_bamboo_mat import ORIGIN

# Mirrored arm IK seed and thumb angles in Public robot order.
SEED = [
    2.21498571,
    -0.86694403,
    -0.79072803,
    -2.00113165,
    1.15469665,
    0.57369824,
    0.37988918,
    0.10,
    1.2,
    0.49,
    0.35,
    0.15,
]

# Postures calibrated against the RevoTron distal pad surfaces. For each
# inclination of the contact normal (degrees from vertical), the first two
# values are the common tangent's Y/Z offset from the hand base in mm.
# The remaining four groups are index through little finger angles in radians.
# fmt: off
TANGENTS = np.array([
    [-55, 144.9362215, -111.06676594,
     0.09, 0.30883476, 0.47683476, 0.47511302, 0.03046559, 0.50328165, 0.35224023, 0.42024805,
     0.08661852, 0.45644822, 0.51718521, 0.36163391, 0.04195474, 0.49873982, 0.36019907, 0.40378036],
    [-40, 157.23849131, -107.69537853,
     0.09, 0.27529495, 0.39829495, 0.37039326, 0.03201078, 0.43191239, 0.27319024, 0.33150545,
     0.0882738, 0.37386514, 0.46083791, 0.25106587, 0.04294895, 0.42592861, 0.29574967, 0.29850139],
    [-25, 168.87761208, -102.03834669,
     0.09, 0.24175513, 0.31975513, 0.26567351, 0.03387407, 0.36400358, 0.19763846, 0.24066651,
     0.090307, 0.29282056, 0.40919856, 0.13735664, 0.04423389, 0.35542175, 0.23132733, 0.19506474],
    [-10, 180.55977727, -93.17604541,
     0.09, 0.20821531, 0.24121531, 0.16095375, 0.03644112, 0.27324015, 0.1372429, 0.16573744,
     0.09306154, 0.23745813, 0.30792747, -0.05914317, 0.03949212, 0.27240282, 0.15724245, 0.10264876],
    [5, 189.50240567, -83.51490948,
     0.09, 0.1746755, 0.1626755, 0.056234, 0.037924, 0.20062106, 0.08490702, 0.06409971,
     0.09471747, 0.17461429, 0.20822602, -0.14089809, 0.03927359, 0.19652116, 0.09782713, 0.01591122],
    [20, 197.14875869, -71.61517569,
     0.09, 0.11113568, 0.08413568, -0.04848576, 0.03671876, 0.11995733, 0.03358059, -0.04492433,
     0.0938226, 0.11327394, 0.0773372, -0.20585887, 0.03939098, 0.11994711, 0.02787522, -0.08903332],
    [32, 202.26656686, -60.53877552,
     0.09, 0.04830383, 0.02130383, -0.13226156, 0.02800327, 0.04560152, -0.0019938, -0.13941431,
     0.08522123, 0.10512512, -0.14319998, -0.20055811, 0.03610881, 0.05209629, -0.03022176, -0.17020016],
    [43, 205.34310393, -50.46873834,
     0.09, -0.00929204, -0.03629204, -0.20905605, 0.02532865, -0.02238576, -0.02732841, -0.21465465,
     0.08270975, 0.02320644, -0.14319998, -0.31212688, 0.02900324, -0.00271468, -0.08296933, -0.25890001],
    [52, 207.2019111, -39.15867532,
     0.09, -0.05641593, -0.08341593, -0.2718879, 0.03717516, -0.0905, -0.08954962, -0.22861996,
     0.09523951, -0.0905, -0.14319998, -0.31999996, 0.03017259, -0.08369852, -0.1279347, -0.29720059],
])
# fmt: on

# Uniform knots of the two pad paths. Columns are forward displacement
# from the near edge (mm), height over the table (mm) and tangent angle
# (degrees). The smaller remaining roll calls for a lower second stroke.
FIRST = [
    (-33, 58, 49),
    (-19, 55, 48),
    (0, 63, 36),
    (24, 65, 20),
    (52, 65, 5),
    (80, 63, -9),
    (109, 56, -22),
    (136, 46, -35),
    (159, 36, -47),
]
SECOND = [
    (160, 49, 49),
    (173, 49, 48),
    (191, 52, 36),
    (212, 56, 22),
    (236, 56, 7),
    (265, 54, -6),
    (296, 48.3, -19),
    (331, 33.4, -36),
    (369, 6, -54),
]


def solve(robot, path):
    """Track pad tangents along the roll while keeping the wrists overhand."""
    shape = PchipInterpolator(TANGENTS[:, 0], TANGENTS[:, 1:])
    q = np.tile([*SEED, *([0.0] * 16)], (2, 1))
    old = robot.palms(q)[:, :3, 3]
    commands = []
    for y, z, angle in path:
        tip = shape(angle)
        target = np.tile(ORIGIN, (2, 1))
        target[:, 0] = [-0.167, 0.167]
        target[:, 1:] += ([y, z] - tip[:2]) / 1000
        q = robot.shift(q, target - old)
        old = target
        q[:, 12:] = tip[2:]
        commands.append(q)
    return np.stack(commands)


def stroke(robot, knots, *, preload=None):
    t = np.linspace(0, 1, 117)
    phase = np.linspace(0, 1, len(knots))
    path = PchipInterpolator(phase, knots)(t)
    if preload is not None:
        # Compensate for deflection under the weight of the double winding.
        path[:, 1] += PchipInterpolator(phase, preload)(t)
    q = solve(robot, path)

    def ramp(start):
        u = np.clip((t - start) / (1 - start), 0, 1)
        return u**2 * (3 - 2 * u)

    # The index clears the crown while the three distal pads roll over it.
    q[:, :, 13] -= (0.10 * ramp(0.58))[:, None]
    q[:, :, [17, 21, 25]] += (0.02 * ramp(0.63))[:, None, None]
    return gaussian_filter1d(q, 2.3, axis=0, mode="nearest")


def plan(robot):
    frames = []

    def add(label, rows):
        frames.extend((label, q) for q in rows)

    def move(label, ticks, goal):
        add(label, joint_spline(frames[-1][1], (ticks, goal)))

    first = stroke(robot, FIRST, preload=[0, 0, -3.8, -4.5, -4, -1.8, -0.6, 0, 1])[:-6]
    # A small extra flexion keeps the right middle pad seated at the apex.
    first[:, 1, 17] += 0.016 * np.exp(-(((np.arange(len(first)) / 116 - 0.62) / 0.085) ** 2))
    second = stroke(robot, SECOND)
    add("Home", [robot.home] * 6)
    move("Reach", 111, robot.shift(first[0], [0, 0, 0.075]))
    move("Lower", 46, first[0])
    add("Align", [first[0]] * 10)
    add("Seat 1", first[1:14])
    add("Push 1", first[14:109])
    add("Roll off 1", first[109:])
    move("Lift", 32, robot.shift(first[-1], [0, 0.010, 0.065]))

    # Let the roll settle freely while the fingers extend and return to the
    # rear tangent. Both hands travel forward together to re-establish load.
    move("Reposition", 70, robot.shift(second[0], [0, -0.052, 0.085]))
    add("Mid hold", [frames[-1][1]] * 30)
    move("Advance", 44, robot.shift(second[0], [0, 0, 0.065]))
    move("Lower 2", 43, second[0])
    add("Align 2", [second[0]] * 7)
    add("Seat 2", second[1:14])
    add("Push 2", second[14:102])
    add("Roll off 2", second[102:])
    move("Raise", 41, robot.shift(second[-1], [0, 0.015, 0.077]))
    move("Withdraw", 126, robot.home)
    add("Settle", [robot.home] * 133)
    targets = np.stack([q for _, q in frames])
    lo, hi = robot.bounds[..., 0], robot.bounds[..., 1]
    require(np.all((targets >= lo) & (targets <= hi)), "Joint limit in mat motion")
    return frames
