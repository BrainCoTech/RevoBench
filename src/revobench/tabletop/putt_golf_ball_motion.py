"""Reach a free-standing putter, close both hands, then rock the arms together."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..motion import joint_spline
from .safety import SHOULDER_M, require
from .verify_putt_golf_ball import ADDRESS, ORIGIN, PARK

# Lead (left) above trail (right). Within each hand the rows are the arm,
# thumb (CMP, CMR, MCP, PIP, DIP), then index through little finger.
# The thumbs run down the flat and the other fingers curl around the back.
# fmt: off
CLOSED = np.array([
    [ 0.58361474, -1.26989616,  0.60704373, -1.61436243, -2.99585766, -0.20020554,  0.60894279,
      0.58155481,  1.33826694,  0.90180582,  0.13547623,  0.09136197,
     -0.09200840,  0.58609096,  1.10863702,  1.40803038,
     -0.13999000,  1.38894364,  1.02955205,  0.89499337,
     -0.20500999,  1.55999986,  1.08921233,  0.49145657,
     -0.30001000,  1.55999984,  1.22354791,  0.44000016],
    [ 0.92571378, -1.67237485,  0.71513422, -0.48260517, -2.99498500,  0.45092168,  0.37848350,
      0.43565450,  1.26306211,  0.89426139,  0.17651367, -0.01559217,
     -0.09200687,  0.76037665,  1.24071550,  1.28814009,
     -0.13999000,  1.40468794,  1.07933776,  0.88696364,
     -0.20499027,  1.55999986,  1.11093100,  0.50873184,
     -0.30000983,  1.55999983,  1.20660383,  0.44000013],
])
VIA = np.array([
    [[ 1.87887456, -0.84519002, -1.52950058, -2.05142707, -0.44203243,  0.48480346,  0.47045683],
     [ 1.84565568, -0.85210027, -1.49035060, -1.96300119, -0.40159787,  0.43035092,  0.43850593]],
    [[ 1.65306124, -0.44208034, -1.10109423, -1.80212707, -1.16851976,  0.30224363,  0.61437281],
     [ 1.38061686, -0.64845853, -0.80078943, -1.54295837, -1.06425511,  0.28094023,  0.61975321]],
    [[ 0.82997990, -0.53980865,  0.10487294, -1.59612460, -1.83417991,  0.09517085,  0.66713033],
     [ 0.76837982, -0.81387008,  0.19831369, -1.32934677, -1.92007551,  0.08587508,  0.66054926]],
    [[ 0.52540914, -0.93842736,  0.65430383, -1.68289783, -2.59615660, -0.15672664,  0.64043173],
     [ 0.66156118, -1.22181146,  0.62122944, -1.11824215, -2.65582950,  0.09740969,  0.45982222]],
])
# fmt: on


def ease(t):
    return t**3 * (10 + t * (6 * t - 15))


def plan(robot):
    grip = CLOSED.copy()
    opened = grip.copy()
    opened[:, 9] -= 0.11
    opened[:, 13::4] -= [0.43, 0.83, 0.72, 0.69]
    opened[:, 14::4] -= 0.38
    opened[:, 15::4] -= 0.25
    grip[:, 9] += [0.066, 0.035]
    grip[:, 10] += [0.045, 0.054]
    grip[:, 11] += [0.088, 0.085]
    grip[:, 7] += [-0.059, -0.067]
    grip[:, 13::4] += [[0.042, 0.04, 0.016, 0.017], [-0.102, 0.015, 0.012, 0.013]]
    grip[:, 14::4] += [[0.075, 0.061, 0.077, 0.065], [0.016, 0.068, 0.071, 0.06]]
    grip[:, 15::4] += [[0.067, 0.034, 0.05, 0.044], [0.09, 0.033, 0.04, 0.038]]
    grip = robot.shift(grip, [[0.00226, -0.0006, 0.0], [-0.0047, 0.0006, 0.0002]])
    origin = ORIGIN + [PARK / 1000, 0, 0]
    away = np.array([[-0.065, 0, 0], [0.065, 0, 0]])
    opened = robot.shift(opened, [[-0.004, -0.006, 0.017], [0.004, 0.0, 0.0]])
    ready = robot.shift(opened, away)
    path = [("Ready", robot.home)] * 12

    def move(label, ticks, goal):
        path.extend((label, q) for q in joint_spline(path[-1][1], (ticks, goal)))

    def hold(label, ticks):
        path.extend((label, path[-1][1]) for _ in range(ticks))

    def translate(label, ticks, delta):
        last = 0
        for u in ease(np.arange(1, ticks + 1) / ticks):
            path.append((label, robot.shift(path[-1][1], (u - last) * delta)))
            last = u

    # VIA was fitted to the short SLERP arc from home to each open palm.
    # J3 and J5 counter-rotate, keeping both palms inward on approach.
    approach = []
    for arm, fraction, ticks in zip(VIA, (0.22, 0.41, 0.61, 0.80), (50, 45, 45, 45), strict=True):
        q = robot.home + fraction * (ready - robot.home)
        q[:, :7] = arm
        approach.append((ticks, q))
    path.extend(("Reach", q) for q in joint_spline(robot.home, *approach, (45, ready)))
    translate("Surround grip", 52, -away)
    hold("Surround grip", 12)
    move("Close hands", 50, grip)
    hold("Close hands", 22)
    # Take up the twist due to the head weight as the sole leaves the turf.
    # Only hand contacts support the free club once it clears the green.
    palms = robot.palms(grip)[:, :3, 3]
    preload = np.array([0.042, -0.006, 0.026])
    origin = origin + 0.565 * ADDRESS.as_matrix()[:, 2]
    last = 0
    for u in ease(np.arange(1, 43) / 42):
        previous = Rotation.from_rotvec(last * preload)
        rot = Rotation.from_rotvec(u * preload) * previous.inv()
        relative = previous.apply(palms - origin)
        delta = rot.apply(relative) - relative
        delta += (u - last) * np.array([0.0, 0.0, 0.015])
        path.append(("Lift", robot.shift(path[-1][1], delta, rot.as_rotvec())))
        last = u
    translate("Address", 28, np.array([0.0027, 0.0, -0.01225]))
    hold("Address", 22)

    # Both wrists follow the same rotation about a horizontal shoulder-height
    # axis. A continuous forward arc takes the face through the ball.
    pivot = np.array([ORIGIN[0] + PARK / 1000 - 0.007, ORIGIN[1], SHOULDER_M])

    def rock(label, ticks, angle):
        last = 0
        for u in ease(np.arange(1, ticks + 1) / ticks):
            q = path[-1][1]
            turn = np.array([0, (u - last) * angle, 0])
            rel = robot.palms(q)[:, :3, 3] - pivot
            delta = Rotation.from_rotvec(turn).apply(rel) - rel
            # Raise the sole a further 3 mm during the draw-back so the
            # returning face can pass low over the turf without dragging.
            if label == "Backswing":
                delta[:, 2] += (u - last) * 0.003
            path.append((label, robot.shift(q, delta, turn)))
            last = u

    rock("Backswing", 48, -0.056)
    start = len(path)
    rock("Putt", 21, 0.095)
    hold("Follow through", 22)

    def pulse(t, width):
        return np.sin(np.pi * np.clip(t / width, 0, 1))

    # Match wrist travel despite the different arm configurations. These
    # offsets are relative to the pendulum arc and act on the arms only.
    for i in range(len(path) - start):
        label, pose = path[start + i]
        lift = pulse(i + 1, 20) ** 3
        correction = np.tile([0, 0, 0.00025 * lift], (2, 1))
        correction[:, 1] += lift * np.array([0.0005, -0.0005])
        correction[:, 2] += 0.002 * pulse(i - 11, 25) ** 3
        correction[:, 0] += lift * np.array([1.9, -1.9]) * 0.001
        correction[:, 2] += lift * np.array([-2.55, 2.55]) * 0.001
        tail = pulse(i - 9, 31) ** 2
        correction += np.array([[0.2, -1.65, 2.7], [-0.2, 1.65, -2.7]]) * (tail * 0.001)
        # Keep the lead fingertips loaded as the club accelerates.
        pose = pose.copy()
        pressure = pulse(i - 9, 19) ** 2
        pose[0, 13::4] += pressure * np.array([0.044, 0.008, 0, 0])
        pose[0, 14::4] += pressure * np.array([0.05, 0.02, 0.037, 0.034])
        pose[0, 15::4] += pressure * np.array([0.02, 0.01, 0.03, 0.02])
        pose[0, 9] += pressure * 0.012
        pose[1, 9] += pressure * 0.046
        path[start + i] = label, robot.shift(pose, correction)

    # Ease the shaft back toward vertical while clearing the sole. Both
    # hands follow the same arc, with room left at the forearm roll limits.
    held = path[-1][1]
    rel = robot.palms(held)[:, :3, 3] - origin
    for u in ease(np.arange(1, 46) / 45):
        angle = np.array([0, -0.028, 0]) * u
        shift = Rotation.from_rotvec(angle).apply(rel) - rel
        shift += np.array([0, 0, 0.024]) * u
        path.append(("Lift clear", robot.shift(held, shift, angle)))

    # Start clearing the sole during follow-through, with zero endpoint velocity.
    for i in range(40):
        label, pose = path[start + 20 + i]
        up = np.sin(np.pi * i / 40) ** 2
        path[start + 20 + i] = label, robot.shift(pose, [0, 0, 0.009 * up])
    hold("Watch ball", 260)

    q = np.stack([value for _, value in path])

    # Compensate different shoulder, elbow and wrist drive time constants.
    arm = q[:, :, :7]
    bias = np.array([0.05] * 3 + [1 / 15] * 2 + [0.10] * 2) - 0.060
    arm += 60 * np.gradient(arm, axis=0) * bias
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((low <= q) & (q <= high)), "Joint limit")
    require(np.max(np.abs(np.diff(q, axis=0))) * 60 <= 2, "Joint speed")
    return [(label, sample) for (label, _), sample in zip(path, q, strict=True)]
