"""Original enamel tabletop cooler, in millimetres relative to the right hinge."""

from math import cos, pi, sin

import numpy as np
from build_bun_weighing import hull, mm, slab, surface, xform
from build_open_fridge import DARK, SILVER, WHITE, bind, finish
from pxr import UsdShade, Vt

MINT = (0.115, 0.63, 0.53)
CREAM = (0.96, 0.90, 0.76)


def polished(mesh, material, end=(0, -1, 0)):
    """Smooth the curved highlights between adjacent rings of the rolled edges."""
    count = mesh.GetFaceVertexCountsAttr().Get()[0]
    points = np.asarray(mesh.GetPointsAttr().Get()).reshape(-1, count, 3)
    tangent = np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)
    normals = np.cross(tangent, np.gradient(points, axis=0))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    normals[0], normals[-1] = -np.array(end), end
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3)))
    mesh.SetNormalsInterpolation("vertex")
    bind(mesh, material)


def panel(root, name, xyz, size, radius, material):
    """Rounded rectangle on the front or rear face."""
    w, d, h = size
    radius = min(radius, min(w, h) / 2 - 0.05)
    face = slab(root, name, (0, 0, 0), (w, h, d), radius, WHITE, min(0.8, d / 4))
    face.AddTranslateOp().Set(mm(xyz))
    face.AddRotateXOp().Set(90)
    bind(face, material)
    return face


def decorate(case, door, width=394, height=448):
    paint = finish(case, "enamel", MINT, 0.13, 0.21)
    liner = finish(case, "ivory", CREAM, 0, 0.33)
    trim = finish(case, "nickel", SILVER, 0.84, 0.22)
    shadow = finish(case, "rubber", (0.032, 0.083, 0.083), 0.07, 0.49)
    accent = finish(case, "champagne", (0.94, 0.59, 0.23), 0.62, 0.25)
    ice = finish(case, "digits", (0.50, 1.0, 0.91), glow=True)
    cx, cz = -width / 2, height / 2

    # Sweep the rounded cabinet continuously from the back around the lip and into the tub.
    def ring(y, margin, radius, bottom=None, top=None):
        low = margin if bottom is None else bottom
        high = height - (margin if top is None else top)
        points = []
        corners = (
            (-margin - radius, high - radius),
            (-width + margin + radius, high - radius),
            (-width + margin + radius, low + radius),
            (-margin - radius, low + radius),
        )
        for j, (x, z) in enumerate(corners):
            for i in range(9):
                a = (j + i / 8) * pi / 2
                points.append((x + radius * cos(a), y, z + radius * sin(a)))
        return points

    outer = [
        ring(269, 12, 15),
        ring(268, 7, 20),
        ring(265, 3, 24),
        ring(261, 1, 26),
        ring(257, 0, 27),
        ring(7, 0, 27),
        ring(3, 1, 26),
        ring(1, 3, 24),
        ring(0, 7, 20),
    ]
    inner = [
        ring(0, 13, 16, 33, 15),
        ring(1, 16, 14, 36, 18),
        ring(5, 18, 12, 38, 20),
        ring(242, 18, 12, 38, 20),
        ring(248, 20, 10, 40, 22),
        ring(250, 26, 4, 46, 28),
    ]
    body = surface(case, "cabinet", outer + inner, MINT)
    polished(body, paint)
    first = 1 + len(outer) * len(outer[0])
    faces = list(range(first, len(body.GetFaceVertexCountsAttr().Get())))
    interior = UsdShade.MaterialBindingAPI(body.GetPrim()).CreateMaterialBindSubset(
        "interior", faces
    )
    bind(interior, liner)
    lamp = finish(case, "diffuser", (1.0, 0.97, 0.86), glow=True)
    panel(case, "frame", (cx, 250, height - 103), (164, 1, 23), 10, trim)
    panel(case, "light", (cx, 249.5, height - 103), (157, 1, 17), 8, lamp)
    for i in range(4):
        panel(case, f"vent_{i}", (cx, 269.4, 54 + 9 * i), (width * 0.48, 1, 4), 2, shadow)

    panel(door, "seal", (cx, -6.75, cz), (width - 14, 4.5, height - 20), 21, shadow)
    panel(door, "lining", (cx, -4.7, cz + 9), (width - 39, 3.4, height - 61), 14, liner)
    panel(door, "edge", (cx, -9, cz), (width - 4, 3, height - 12), 26, trim)
    front = [
        ring(-10, 2, 26, 6, 6),
        ring(-12, 0, 28, 4, 4),
        ring(-20, 0, 28, 4, 4),
        ring(-25, 1, 27, 5, 5),
        ring(-30, 5, 23, 9, 9),
        ring(-33, 10, 18, 14, 14),
        ring(-33.8, 16, 12, 20, 20),
    ]
    polished(surface(door, "front", front, MINT), paint)

    handle_x = -287
    pull = xform(door.GetStage(), str(door.GetPath().AppendChild("pull")), (handle_x, -87, 0))
    profile = [(8, 119), (10.5, 120), (10.9, 122), (10.9, 350), (10.5, 352), (8, 353)]
    polished(hull(pull, "steel", profile, SILVER), trim, (0, 0, 1))
    for i, z in enumerate((127, 345)):
        bind(slab(door, f"post_{i}", (handle_x, -61, z), (16, 52, 16), 5, SILVER, 3), trim)
        panel(door, f"socket_{i}", (handle_x, -34, z), (25, 2, 25), 12, shadow)
        bind(hull(pull, f"band_{i}", [(11, z - 1), (11, z + 1)], SILVER), accent)

    # A dark glass temperature window with a luminous four, degree sign and C.
    x, z = -width * 0.23, height - 65
    panel(door, "bezel", (x, -33.9, z), (79, 0.6, 39), 17, trim)
    glass = finish(case, "glass", DARK, 0.19, 0.16)
    panel(door, "screen", (x, -34.2, z), (74, 0.5, 34), 15, glass)
    bars = (
        (-20, 5, 2.7, 12),
        (-8, 0, 2.7, 22),
        (-14, 0, 14, 2.7),
        (0, 9, 4, 4),
        (8, 0, 2.7, 22),
        (14, 9.6, 13, 2.7),
        (14, -9.6, 13, 2.7),
    )
    for i, (dx, dz, w, h) in enumerate(bars):
        panel(door, f"number_{i}", (x + dx, -34.6, z + dz), (w, 0.5, h), 1.3, ice)

    # A winged ice crystal on the enamel.
    z = height * 0.65
    for i, length in enumerate((60, 45, 30)):
        for side in (-1, 1):
            pos = (cx + side * (18 + length / 2), -34.1, z + 6 - 6 * i)
            panel(door, f"wing_{i}_{side + 1}", pos, (length, 0.9, 2.4), 1.2, trim)
    panel(door, "badge", (cx, -34, z), (31, 0.8, 31), 15.5, accent)
    panel(door, "inlay", (cx, -34.4, z), (25, 0.4, 25), 12.5, shadow)
    for i in range(3):
        star = panel(door, f"ray_{i}", (cx, -34.75, z), (2.3, 0.3, 19), 1.1, liner)
        star.AddRotateZOp().Set(60 * i)
