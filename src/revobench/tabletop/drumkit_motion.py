"""Matched grip. Coordinates in the Public frame, stick +Z from butt to olive."""

import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
STICKS = tuple(side + "_drumstick" for side in SIDES)
PIECES = ("snare", "floor_tom", "crash", "ride")
BODIES = STICKS + PIECES
DIGITS = ("thumb", "index", "middle", "ring", "little")
RATE, SUBSTEPS = 60, 8
HZ = RATE * SUBSTEPS
TIP = 0.245
# Centre, nominal radius, tilt, effective moving mass, stiffness, damping and stop.
# Head coordinates refer to the playing surface, cymbals to the centre of the bell.
KIT = {
    "snare": ((-0.212, 0.573, 0.982), 0.1778, 5, 0.11, 1350, 22, 0.024),
    "floor_tom": ((0.212, 0.573, 0.982), 0.2032, 5, 0.14, 1150, 20, 0.026),
    "crash": ((-0.358, 0.868, 1.115), 0.2032, 9, 0.68, 2.2, 0.28, 24),
    "ride": ((0.358, 0.868, 1.115), 0.2286, 9, 0.95, 3.6, 0.45, 20),
}

# Inverse kinematics in the native hand-base frame. The shank crosses the
# palm obliquely, with the thumb pointing along its working end.
GRIP = np.array([0.0195951038, 0.0, 0.096])
AXIS = np.array([[0.02, -1.0, 0.096], [0.02, 1.0, 0.096]])
AXIS /= np.linalg.norm(AXIS, axis=1, keepdims=True)
LEVER = 0.305
START = np.array(
    [
        [
            1.595091663,
            -1.423076088,
            -1.363126062,
            -1.972626212,
            1.853620663,
            0.966887426,
            -0.711162215,
        ],
        [
            1.594304,
            -1.418672394,
            -1.361001159,
            -1.973652197,
            1.853251691,
            0.967821,
            -0.717815834,
        ],
    ]
)
OPEN = np.tile(
    [
        0.33372,
        1.35746,
        0.25694,
        0.36367,
        0.34244,
        -0.0080837,
        1.3108511,
        1.5056872,
        1.4314813,
        -0.0013897,
        1.4220275,
        1.4363102,
        1.1799281,
        -0.000088,
        1.3819146,
        1.4655851,
        1.2081205,
        -0.0349494,
        1.2629215,
        1.5184838,
        1.5062552,
    ],
    (2, 1),
)
HOLD = OPEN.copy()
HOLD[:, 0] -= 0.019
HOLD[:, [2, 7, 11, 15, 19]] += np.array([0.012, 0.074, 0.083, 0.092, 0.080])
HOLD[:, [3, 8, 12, 16, 20]] += np.array([0.004, 0.062, 0.06, 0.06, 0.079])


def stick_start(i):
    sign = (-1, 1)[i]
    direction = Rotation.from_euler("ZX", [sign * 41, 1], degrees=True).apply([0, 1, 0])
    x = np.cross([0, 0, 1], direction)
    x /= np.linalg.norm(x)
    rotation = np.column_stack((x, np.cross(direction, x), direction))
    return np.array([sign * 0.15, 0.675, 1.026]) - TIP * direction, rotation


# Low and high tiers, each with impact and raised wrist configurations.
LOW = np.array(
    [
        [
            [
                1.6542283,
                -1.33829599,
                -1.2429872,
                -2.17507773,
                2.37185317,
                0.84907115,
                -1.25272074,
            ],
            [
                1.65398531,
                -1.33818598,
                -1.24338723,
                -2.17592626,
                2.37048579,
                0.84610427,
                -1.25551597,
            ],
        ],
        [
            [
                1.68479018,
                -1.34162515,
                -1.30014043,
                -2.28545323,
                2.19990556,
                0.95182343,
                -1.13352125,
            ],
            [
                1.68476945,
                -1.34166199,
                -1.30081168,
                -2.2863624,
                2.19876605,
                0.94870146,
                -1.13636856,
            ],
        ],
    ]
)
HIGH = np.array(
    [
        [
            [
                1.27780165,
                -0.99685984,
                -1.39709001,
                -1.8896327,
                1.78789586,
                0.80399149,
                -1.14988113,
            ],
            [
                1.27737969,
                -0.99610999,
                -1.39720245,
                -1.8900581,
                1.78650866,
                0.80164916,
                -1.1531028,
            ],
        ],
        [
            [
                1.29985425,
                -1.04018272,
                -1.51484242,
                -1.96436063,
                1.63873609,
                0.86141611,
                -1.04444625,
            ],
            [
                1.29964778,
                -1.03926661,
                -1.51512,
                -1.96481399,
                1.63752605,
                0.85917345,
                -1.04783844,
            ],
        ],
    ]
)

# Eight subdivisions per bar, one letter per hand. The tom supplies the bass pulse.
PARTS = (
    ("C.S.s.S.", "..S.s.S.", "C.S...Ss", "..S.C.S.", "C.S.s.S.", "SsSsS.S.", "C"),
    ("T.R.T.R.", "Tt..T.R.", "T.R.Tt..", "T.Rr..T.", "T.R.T.R.", "TtTtTtTt", "T"),
)
FIRST = 48
EIGHTH = 16
TICKS = FIRST + 48 * EIGHTH + 66


def strokes(side):
    for slot, letter in enumerate("".join(PARTS[side])):
        if letter != ".":
            yield (
                FIRST + slot * EIGHTH,
                PIECES["STCR".index(letter.upper())],
                letter.isupper(),
            )


def plan():
    from scipy.interpolate import PchipInterpolator

    initial = np.column_stack((START, OPEN))
    targets = np.tile(initial, (TICKS, 1, 1))
    targets[:, :, 7:] = HOLD
    # Close against gravity, then redistribute pressure from the outer
    # knuckles to the palm before starting the forearm swing.
    targets[:, :, [13, 25]] -= 0.020
    targets[24:, :, [13, 25]] += 0.015
    targets[:2, :, [9, 15, 19, 23, 27]] += np.array([0.004, 0.095, 0.13, 0.13, 0.0])
    targets[:2, :, [14, 18, 22, 26]] += np.array([0.019, 0.075, 0.039, 0.0])
    targets[0, :, 7] -= 0.020
    t = np.arange(TICKS) + 1
    for i in range(2):
        beats = list(strokes(i))
        u = PchipInterpolator(
            [12] + [j for j, p, _ in beats] + [TICKS - 12],
            [0] + [float(p in PIECES[2:]) for _, p, _ in beats] + [0],
        )(np.clip(t, 12, TICKS - 12))
        # Raised wrist on the approach. Round the bottom over several ticks.
        height = np.full(TICKS, 0.67)
        for idx, (j, p, strong) in enumerate(beats):
            before = beats[idx - 1][1] if idx else PIECES[i]
            delay = (t - j) / 10
            pulse = 0.5 + 0.5 * np.cos(np.pi * np.minimum(abs(delay), 1))
            amp = (
                0.591
                if p in PIECES[:2]
                else (0.507 if idx == 0 else (0.554 if i == 0 else 0.552))
            )
            if idx and beats[idx - 1][0] == j - 16:
                amp += 0.037 if p in PIECES[:2] else 0.004
                if p == "floor_tom" and j >= FIRST + 40 * EIGHTH:
                    amp += 0.017
                    if j >= FIRST + 47 * EIGHTH:
                        amp += 0.021
            if p in PIECES[:2] and before != p:
                amp -= 0.051 if j - beats[idx - 1][0] == 32 else 0.016
            if p in PIECES[2:] and j >= FIRST + 32 * EIGHTH:
                amp += 0.014
            if j == FIRST + 48 * EIGHTH:
                amp += 0.010
            if not strong:
                amp -= 0.004
            height -= amp * pulse
            # Anticipate the brief unload at impact by closing the thumb.
            brace = 0.087 if idx == 0 or p == before else 0.075
            # A second tap on a swinging cymbal meets the bow earlier.
            lead = int(p == before and p in PIECES[2:])
            phase = t - j + lead
            targets[:, i, 7] -= brace * np.maximum(
                0, 1 - abs(phase) / np.where(phase <= 0, 4, 3)
            )
        low = LOW[0, i] + (LOW[1, i] - LOW[0, i]) * height[:, None]
        high = HIGH[0, i] + (HIGH[1, i] - HIGH[0, i]) * height[:, None]
        q = low + u[:, None] * (high - low)
        mix = np.clip((t - 10) / 18, 0, 1)
        q = START[i] + (q - START[i]) * (mix**2 * (3 - 2 * mix))[:, None]
        # Lead the viscous term of the native arm drives.
        targets[:, i, :7] = q + np.gradient(q, axis=0) * np.array(
            [3.0, 3.0, 3.0, 4.0, 4.0, 6.0, 6.0]
        )
    return targets


def adjust(command, palms, sticks, correction, tick):
    """Correct the stroke height for slow changes in the measured grasp."""
    desired = command.copy()
    local = Rotation.from_quat(palms[:, 3:]).inv()
    axis = Rotation.from_quat(sticks[:, 3:]).as_matrix()[:, :, 2]
    tip = local.apply(sticks[:, :3] + axis * TIP - palms[:, :3])
    offset = tip - (GRIP + LEVER * AXIS)
    error = -offset[:, 0] - 0.17 * offset[:, 2]
    correction += 0.16 * (error - correction)
    # Let the thumb follow measured shaft rotation at its fulcrum.
    hinge = local.apply(sticks[:, :3] + axis * 0.068 - palms[:, :3])
    displacement = hinge - (GRIP + (LEVER - TIP + 0.068) * AXIS)
    desired[:, 7] += np.clip(
        (displacement[:, 0] - 0.66 * displacement[:, 2]) * 9.8, -0.16, 0.08
    )
    for i in range(2):
        blend = np.clip((START[i, 0] - command[i, 0]) / 0.36, 0, 1)
        gain = (LOW[1, i] - LOW[0, i]) * (1 - blend) / 0.098 + (
            HIGH[1, i] - HIGH[0, i]
        ) * blend / 0.102
        desired[i, :7] -= (
            gain
            * correction[i]
            * np.clip(min(tick - 10, TICKS - tick - 28) / 12, 0.0, 1.0)
        )
    return desired
