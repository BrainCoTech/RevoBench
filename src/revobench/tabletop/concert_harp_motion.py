"""Two-part harp reduction of Pachelbel's Canon in D.

Source: Gustav Beckmann, Johann Pachelbel als Kammerkomponist, Archiv
für Musikwissenschaft 1/2 (1919), pp. 267–274. First violin over two
ground-bass statements, with broken fifths and a closing tonic.
"""

from functools import lru_cache, partial

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..motion import forward, reach
from .concert_harp_model import KNOT, Y
from .safety import require

# String numbers increase towards the treble. Fingering uses the concert
# convention 1 thumb, 2 index, 3 middle, 4 ring. The little finger follows.
FIRST = 112
BEAT = 50
TICKS = FIRST + 16 * BEAT + 86
BASS = (8, 5, 6, 3, 4, 1, 4, 5)
MELODY = (24, 23, 22, 21, 20, 19, 20, 21, 22, 21, 20, 19, 18, 17, 18, 16, 15)


def part(side):
    if side:
        fingers = (1, 2, 1, 2, 3, 4, 3, 2, 1, 2, 3, 4, 3, 4, 2, 3, 4)
        return [
            (FIRST + i * BEAT, k, f) for i, (k, f) in enumerate(zip(MELODY, fingers, strict=True))
        ]
    line = []
    for i, k in enumerate(BASS * 2):
        beat = FIRST + i * BEAT
        line.append((beat, k, (2, 3, 2, 4, 3, 4, 3, 2)[i % 8]))
        if i < 8:
            line.append((beat + BEAT // 2, k + 4, (1, 1, 1, 2, 2, 3, 2, 1)[i]))
    return line + [(FIRST + 16 * BEAT, 8, 2)]


# Calibrated tangent points on the rubber hulls in the wrist orientations
# below. Aim just behind the leading edge to leave clearance to the nail.
PADS = (
    np.array(
        [
            [
                [107.366, 64.056, 91.43],
                [103.373, 176.898, 33.351],
                [102.461, 186.135, 3.145],
                [98.529, 181.23, -26.305],
            ],
            [
                [103.717, 37.955, 108.785],
                [104.991, 163.928, 72.701],
                [106.149, 180.275, 45.263],
                [103.7, 181.401, 15.144],
            ],
        ]
    )
    * 0.001
)


# Wrist clearance (outward, forward, mm) during the quicker left-hand
# crossings. The bass elbow travels appreciably farther on the D2 leap.
CROSSINGS = (
    (1, 2),
    (2, 5),
    (6, 2),
    (5, 5),
    (8, 5),
    (4, 5),
    (9, 0),
    (7, 6),
    (7, 2),
    (8, 5),
    (13, -2),
    (9, 6),
    (8.5, 4),
    (8, 5),
    (7.5, 3),
    (5, 5),
    (9, 5),
)


def placement(robot, side, k, f, outward=0, forward_mm=0, at_rest=False):
    mirror = 1 - 2 * side
    thumb = f == 1
    tilt = ((-13 if thumb else 0), (1 if thumb else 12))[side]
    yaw = -12 if thumb else -14
    rotation = Rotation.from_euler("xzy", [-90 + tilt, yaw, 7], degrees=True).as_matrix()
    reflect = np.diag([-1, 1, 1])
    if side:
        rotation = reflect @ rotation @ np.diag([1, -1, 1])
    pad = PADS[side, f - 1]
    target = np.array(
        [
            mirror * ((0.003 if side == 0 else 0.0039) - pad[0]),
            Y[k] - pad[1],
            KNOT[k] + (-0.038, 0.040)[side] - pad[2],
        ]
    )
    target += np.array([-mirror * outward, forward_mm, 0]) * 0.001
    goal = np.eye(4)
    goal[:3, :3], goal[:3, 3] = rotation, target
    chain, axes, mount = robot.arms[side]
    home = robot.home[side, :7]
    bounds = robot.bounds[side, :7].T
    elbow = np.array([-0.40 * mirror, 0.124, 1.087])

    def error(q):
        arm = forward(chain, axes, q - home)
        pose = arm[-1] @ mount
        turn = Rotation.from_matrix(pose[:3, :3] @ rotation.T).as_rotvec()
        return np.r_[pose[:3, 3] - target, 0.16 * turn, 0.01 * (arm[3, :3, 3] - elbow)]

    fit = least_squares(
        error, [1, -0.98, -0.8, -1.8, -0.58, 0.34, 0.42], bounds=bounds, max_nfev=90
    )
    require(np.linalg.norm(error(fit.x)[:6]) < 0.00015, f"Unreachable string {side} {k} {f}")
    q = np.r_[
        fit.x,
        0.19,
        0.28,
        0.10,
        0.15,
        0.084,
        0.037,
        0.20,
        0.265,
        0.15,
        0,
        0.18,
        0.28,
        0.14,
        -0.03,
        0.19,
        0.295,
        0.16,
        -0.053,
        0.195,
        0.34,
        0.20,
    ]
    if thumb:
        q[7:12] = [0.52, 0.11, 0.08, 0.11, 0.07]
    else:
        q[5 + 4 * f : 8 + 4 * f] = [0.43 + 0.015 * (f - 2), 0.22, 0.085]
    local = chain.copy()
    local[:, :3, :3] = (
        chain[:, :3, :3] @ Rotation.from_rotvec(axes * (fit.x - home)[:, None]).as_matrix()
    )

    def offset(out, along, lift, flex, relaxed=False):
        aim = goal.copy()
        if relaxed:
            rest = Rotation.from_euler("xzy", [-102, -11, 8], degrees=True).as_matrix()
            aim[:3, :3] = rest if side == 0 else reflect @ rest @ np.diag([1, -1, 1])
        aim[:3, 3] += np.array([-mirror * out, along, lift]) * 0.001
        delta = reach(local, axes, mount, *(bounds - fit.x), aim)
        require(delta is not None, f"Blocked wrist {side} {k} {f} {out}")
        pose = q.copy()
        pose[:7] += delta
        pose[7 if thumb else 5 + 4 * f] += flex
        return pose

    return (
        offset(18, 0, 6, -0.09),
        offset(6, 0, 0, -0.045),
        q,
        offset(20, 4, 2, 0.024),
        offset(26, 5, 8, 0.008),
        offset(31, 0, 34, -0.09, True) if at_rest else None,
    )


# MCP, PIP and DIP angles from index through little. The outer fingers
# curl progressively further in free space. Open the knuckles on approach
# to let the working fingertip pass the neighbouring strings on its own.
ARCH = np.array(
    [
        [0.39, 0.55, 0.28],
        [0.39, 0.56, 0.31],
        [0.46, 0.65, 0.36],
        [0.50, 0.71, 0.40],
    ]
)
OPEN = np.array(
    [
        [0.060, 0.50, 0.31],
        [0.082, 0.52, 0.32],
        [0.132, 0.55, 0.34],
        [0.195, 0.61, 0.38],
    ]
)


def finger_flexion(side, path, time):
    """Independent finger motion superposed on the calibrated attack."""
    neutral = path(time)[:, 12:].reshape(-1, 4, 4)[:, :, 1:]
    knots = {0: np.zeros_like(ARCH), 8: np.zeros_like(ARCH)}
    spread = {0: np.zeros(4), TICKS - 1: np.zeros(4)}
    for tick in (62, FIRST - 24):
        knots[tick] = ARCH - neutral[tick]
    for tick, _, f in part(side):
        quick = side == 0 and tick <= FIRST + 8 * BEAT
        open_hand = OPEN.copy()
        if f == 1:
            open_hand[:, 0] += 0.17 if side == 0 else 0.095
        else:
            open_hand[:, 0] -= [0.037, 0.058, 0.072, 0.080]
            open_hand[:, 1] += [0.058, 0.13, 0.165, 0.185]
            open_hand[:, 2] += [0.135, 0.18, 0.20, 0.235]
        # Fan only fingers below the playing pad, retaining the thumb-up line.
        lower = np.arange(2, 6) - f
        for t in (tick - (15 if quick else 24), tick + (9 if quick else 14)):
            spread[t] = np.zeros(4)
        for t in (tick - (8 if quick else 12), tick + 3):
            spread[t] = -np.clip(lower, 0, 3) * (0.038 if f == 1 else 0.070)
        # Keep the working pad on its calibrated attack until the wrist
        # has brought the pad clear. Earlier closure catches adjacent strings.
        for t in (tick - (11 if quick else 20), tick - 5, tick + 4):
            change = open_hand - neutral[t]
            if f > 1:
                change[f - 2] = 0
            knots[t] = change

        close = ARCH.copy()
        if f > 1:
            close += [0.035, 0.045, 0.04]
            close[f - 2] = [0.78, 1.04, 0.56] if quick else [0.91, 1.18, 0.62]
        t = tick + (9 if quick else 12)
        knots[t] = close - neutral[t]
        if not quick:
            knots[t + 3] = close - neutral[t + 3]
            for t in (tick + 22, tick + 23):
                knots[t] = ARCH - neutral[t]
    knots[TICKS - 1] = ARCH - neutral[-1]
    keys = sorted(knots)
    offset = PchipInterpolator(keys, np.stack([knots[t] for t in keys]))
    # Finger drive damping / stiffness is 0.1 s, about six control ticks.
    times = sorted(spread)
    fan = PchipInterpolator(times, np.stack([spread[t] for t in times]))
    return np.concatenate(
        [(fan(time) + 5.95 * fan(time, 1))[:, :, None], offset(time) + 5.95 * offset(time, 1)],
        axis=2,
    )


def plan(robot):
    hands = []
    for side in range(2):
        shape = lru_cache(None)(partial(placement, robot, side))
        home = robot.home[side]
        knots = {0: home, 8: home}
        for tick, k, f in part(side):
            trim = (
                CROSSINGS[(tick - FIRST) // (BEAT // 2)]
                if side == 0 and tick <= FIRST + BEAT * 8
                else (0, 0)
            )
            at_rest = tick in (FIRST, FIRST + 16 * BEAT)
            ready, place, press, release, clear, waiting = shape(k, f, *trim, at_rest)
            if tick == FIRST:
                knots[tick - 34] = waiting
                knots[tick - 27] = waiting
                knots[tick - (15 if side == 0 else 21)] = ready
            if side == 0 and tick <= FIRST + BEAT * 8:
                knots.update(
                    {
                        tick - 12: ready,
                        tick - 9: place,
                        tick - 6: press,
                        tick - 4: press,
                        tick: release,
                        tick + 4: clear,
                    }
                )
            else:
                knots.update(
                    {
                        tick - 20: ready,
                        tick - 13: place,
                        tick - 7: press,
                        tick - 4: press,
                        tick: release,
                        tick + 7: clear,
                    }
                )
        knots[tick + 33] = waiting
        knots[TICKS - 1] = waiting
        keys = sorted(knots)
        path = PchipInterpolator(keys, np.array([knots[t] for t in keys]))
        time = np.arange(TICKS)
        # Compensate the different joint servo time constants. Only
        # position targets are sent, at the 60 Hz control boundary.
        q = path(time) + path(time, 1) * np.r_[[1.45] * 7, [3.65] * 21]
        q[:, 12:].reshape(-1, 4, 4)[:] += finger_flexion(side, path, time)
        hands.append(np.clip(q, *robot.bounds[side].T))
    return np.stack(hands, axis=1)
