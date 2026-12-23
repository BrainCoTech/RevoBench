"""Juice bottles with citrus motifs drawn into the cylindrical surface (millimetres)."""

import numpy as np
from build_bun_weighing import surface
from pxr import Vt

CREAM = (1.0, 0.91, 0.71)
GREEN = (0.008, 0.21, 0.09)
TEAL = (0.004, 0.105, 0.089)


def bottle(parent, name):
    """Build a single closed skin including the printed sleeve and knurled lid."""
    if name == "orange":
        juice, cap, label = (1, 0.355, 0.009), (0.92, 0.067, 0.006), CREAM
        peel, flesh, leaf = (0.94, 0.126, 0.008), (1, 0.506, 0.021), GREEN
    elif name == "lime":
        juice, cap, label = (0.255, 0.63, 0.021), (0.013, 0.33, 0.142), TEAL
        peel, flesh, leaf = (0.117, 0.51, 0.007), (0.644, 0.93, 0.043), (0.106, 0.73, 0.327)
    else:
        raise ValueError(f"Unknown drink {name}")

    # Four repeating panels, each covering a quarter turn. The first faces -Y.
    n = 100
    index = np.arange(n)
    x = index % 25 - 12.5
    step = 2 * np.pi / n
    angle = (index - 12) * step
    loops, colors = [], []

    def ring(r, z, color, theta=angle):
        loops.append(np.column_stack(np.broadcast_arrays(r * np.sin(theta), -r * np.cos(theta), z)))
        colors.extend(np.broadcast_to(color, (n, 3)))

    ring(29, 0, juice)
    ring(31, 0.8, juice)
    ring(32, 3, juice)
    ring(32, 14, juice)
    ring(32, 16, cap)
    ring(32, 17.5, label)
    ring(32, 20, peel)
    # Map concentric squares into circular bands. This keeps the label flush and
    # gives the white pith, eight segments and rind their own faces.
    for j in range(26):
        y = j - 12.5
        a, b = np.abs(x), abs(y)
        radius = np.maximum(a, b)
        edge = a - b
        # Straighten both sides of each diagonal segment boundary.
        inset = np.clip((radius - 1.5) / 1.5, 0, 1) * (radius < 10.5)
        shift = (
            np.select([edge == -1, edge == 0, edge == 1, edge == 2], [0.36, -0.14, 0.14, -0.36], 0)
            * inset
        )
        radius += inset * (np.maximum(2 - np.abs(edge), 0) - 1.3) * 0.33
        xx, yy = np.sign(x) * (a + shift), np.sign(y) * (b - shift)
        scale = np.where(radius == 12.5, 1, 0.99 * radius / np.hypot(xx, yy))
        u, v = np.abs(x + 0.5), abs(y - 0.5)
        d = np.maximum(u, v)
        color = np.tile(label, (n, 1))
        color[d <= 11] = peel
        color[d <= 10] = CREAM
        mask = (d <= 9) & (u != v) & (u != v + 1) & (u != 0) & (v != 0)
        color[mask] = np.where((u[mask] < v)[:, None], juice, flesh)
        ring(32, 52 + 2 * yy * scale, color, angle + (scale * xx - x) * step)

    # A pair of leaves above each slice.
    t = np.clip(np.abs(x) / 8.5, 0, 1)
    middle = 78.5 + t * np.where(x > 0, 11, 8)
    span = 0.13 + 4.12 * np.sin(np.pi * t)
    ring(32, middle - span, label)
    paint = np.tile(label, (n, 1))
    paint[np.abs(x + 0.5) <= 8] = leaf
    ring(32, middle + span, paint)
    ring(32, 93, label)
    ring(32, 95, peel)
    ring(32, 97, label)
    ring(32, 103, juice)
    ring(31, 108, juice)
    ring(29, 111, juice)
    ring(19, 120, juice)
    ring(16.7, 123, juice)
    ring(16, 126, juice)
    ring(16, 134, juice)
    ring(16, 137, cap)
    ring(16, 139, CREAM)
    ring(17, 140, cap)
    flutes = index % 2
    ring(17 - 0.45 * flutes, 141, cap)
    ring(17 - 0.45 * flutes, 154, (1 - 0.3 * flutes[:, None]) * cap)
    ring(16.8, 155, cap)
    ring(15.8, 156, cap)
    mesh = surface(parent, "bottle", loops, juice)
    # surface emits the flat bottom before the ring strips and the lid last.
    tint = np.asarray([juice, *colors[n:], cap], dtype="f")
    mesh.CreateDisplayColorAttr(Vt.Vec3fArray.FromNumpy(tint))
    mesh.GetDisplayColorPrimvar().SetInterpolation("uniform")
    # Use a smooth cylindrical normal through the print, independent of the
    # underlying pattern. Flatten the two end caps.
    xyz = np.array(loops)
    z = xyz[:, :, 2]
    r = np.linalg.norm(xyz[:, :, :2], axis=2)
    nr = np.gradient(z, axis=0)
    nz = -np.gradient(r, axis=0)
    normal = np.dstack([nr * xyz[:, :, 0] / r, nr * xyz[:, :, 1] / r, nz])
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    normal[0] = [0, 0, -1]
    normal[-1] = [0, 0, 1]
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normal.reshape(-1, 3).astype("f")))
    mesh.SetNormalsInterpolation("vertex")
