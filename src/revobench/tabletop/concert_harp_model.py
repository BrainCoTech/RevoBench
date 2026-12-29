"""D major pedal setting and geometry of the two spans of each course (SI)."""

import numpy as np

TASK = "concert_harp"
HZ = 480
SUBSTEPS = 8
SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring")
COUNT = 32
STRINGS = tuple(f"string_{i:02}_{end}" for i in range(COUNT) for end in ("lower", "upper"))
MIDI = tuple(36 + 12 * (i // 7) + (1, 2, 4, 6, 7, 9, 11)[i % 7] for i in range(COUNT))
Y = 0.304 + np.r_[0, np.cumsum(np.linspace(0.0149, 0.0188, COUNT - 1))][::-1]
FRACTION = (Y - Y[-1]) / (Y[0] - Y[-1])
RADIUS = 0.00103 + FRACTION * 0.00052


def soundboard(y):
    return 1.226 - (y - 0.249) * 1.77


def neck(y):
    u = (y - 0.255) / 0.61
    return 1.441 + 0.302 * u - 0.100 * np.sin(1.43 * np.pi * u)


BOTTOM = soundboard(Y)
TOP = neck(Y)
KNOT = 1.234 - 0.176 * FRACTION
LENGTHS = np.column_stack((KNOT - BOTTOM, TOP - KNOT))
CENTRES = KNOT[:, None] + LENGTHS * [-0.5, 0.5]
