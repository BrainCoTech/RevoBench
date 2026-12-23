"""Hardback binding and original vector illustrations for the hinged astronomy book (mm)."""

from math import cos, pi, sin

from build_bun_weighing import box, mm, slab
from pxr import UsdGeom

NAVY = (0.013, 0.043, 0.114)
BLUE = (0.024, 0.114, 0.246)
PAPER = (0.965, 0.867, 0.68)
GOLD = (1, 0.60, 0.135)
EMBER = (0.91, 0.155, 0.042)
AQUA = (0.067, 0.525, 0.65)


class Print:
    """Batch the ink on one side into a single mesh, drawn in reading order."""

    def __init__(self, z, side=1):
        self.z, self.side = z, side
        self.points, self.sizes, self.colors = [], [], []

    def polygon(self, tint, points):
        self.points.extend(mm((x * self.side, y, self.z * self.side)) for x, y in points)
        self.sizes.append(len(points))
        self.colors.append(tint)

    def bar(self, tint, x, y, w, h):
        self.polygon(tint, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)])

    def disc(self, tint, x, y, r):
        self.polygon(
            tint, [(x + r * cos(i * pi / 24), y + r * sin(i * pi / 24)) for i in range(48)]
        )

    def ring(self, tint, x, y, rx, ry, width, start=0, tilt=0):
        def point(i, d):
            a = i * pi / 32
            u, v = (rx - d) * cos(a), (ry - d) * sin(a)
            return x + u * cos(tilt) - v * sin(tilt), y + u * sin(tilt) + v * cos(tilt)

        for i in range(start, 64):
            self.polygon(tint, [point(i, 0), point(i + 1, 0), point(i + 1, width), point(i, width)])

    def write(self, root, name):
        mesh = UsdGeom.Mesh.Define(root.GetStage(), root.GetPath().AppendChild(name))
        mesh.CreatePointsAttr(self.points)
        mesh.CreateFaceVertexCountsAttr(self.sizes)
        mesh.CreateFaceVertexIndicesAttr(list(range(len(self.points))))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDisplayColorAttr(self.colors)
        mesh.GetDisplayColorPrimvar().SetInterpolation("uniform")


def saturn(p, x, y, r, ink=PAPER):
    p.ring(GOLD, x, y, 1.72 * r, 0.42 * r, 0.125 * r, tilt=0.36)
    p.z += 0.03
    p.disc(EMBER, x, y, r)
    p.z += 0.03
    p.disc(GOLD, x - 0.08 * r, y + 0.1 * r, 0.87 * r)
    p.z += 0.03
    p.ring(NAVY, x, y, 1.72 * r, 0.42 * r, 0.195 * r, 32, 0.36)
    p.z += 0.03
    p.ring(ink, x, y, 1.72 * r, 0.42 * r, 0.125 * r, 32, 0.36)


def front(cover):
    p = Print(31.76)
    for x in (-56, 65):
        p.bar(GOLD, x, -99, 0.95, 178)
    for y in (-100, 79):
        p.bar(GOLD, -56, y, 122, 0.95)
    # Geometric ORBIT lettering.
    p.ring(PAPER, -36, 49, 10, 11, 3.2)
    for x in (-19, 4):
        p.bar(PAPER, x, 38, 3.2, 22)
        p.bar(PAPER, x + 3.2, 47.5, 6.8, 12.5)
        p.disc(PAPER, x + 10, 53.75, 6.25)
    p.polygon(PAPER, [(-5, 38), (-1, 38), (-8, 48), (-12, 48)])
    p.bar(PAPER, 7.2, 38, 7.8, 10)
    p.disc(PAPER, 15, 44.25, 6.25)
    p.bar(PAPER, 28, 38, 3.2, 22)
    p.bar(PAPER, 38, 56.8, 18, 3.2)
    p.bar(PAPER, 45.4, 38, 3.2, 19)
    p.z += 0.03
    for x, y in ((-9, 53.75), (14, 53.75), (15, 44.25)):
        p.bar(NAVY, 7.2 if x > 0 else -15.8, y - 3.05, 7.8 if x == 15 else 6.8, 6.1)
        p.disc(NAVY, x, y, 3.05)

    for x, y, r in [(-38, 13, 4), (37, 20, 2), (-24, -65, 2), (46, -54, 5), (-17, 22, 1.3)]:
        p.polygon(PAPER, [(x - r * 0.64, y), (x, y - r), (x + r * 0.64, y), (x, y + r)])
    p.bar(GOLD, -16, -82, 42, 1.2)
    saturn(p, 5, -21, 31)
    p.write(cover, "jacket")


def inside(root, left):
    # Opening around Y reverses both local X and the page normal.
    p = Print(-0.22, -1 if left else 1)
    p.bar(BLUE, -54, 67, 110, 1.5)
    p.bar(EMBER, -54, 72, 38, 3.5)
    p.bar(BLUE, -54, -66, 110, 1)
    if left:
        p.bar(NAVY, -54, -42, 110, 102)
        p.z += 0.03
        for r in (15, 26, 40):
            p.ring(AQUA, 1, 9, r, r, 0.72)
        p.z += 0.03
        for x, y, r, color in [
            (1, 9, 9, GOLD),
            (16, 9, 2.4, PAPER),
            (-20, -6, 4, EMBER),
            (1, 49, 6, AQUA),
        ]:
            p.disc(color, x, y, r)
        for i, w in enumerate((108, 104, 89)):
            p.bar(BLUE, -54, -49 - 5 * i, w, 1.9)
        for i, color in enumerate((GOLD, EMBER, AQUA)):
            x = i * 38 - 49
            p.disc(color, x, -85, 4)
            p.bar(BLUE, x + 8, -86, 18, 2)
    else:
        for i, y in enumerate((44, 1, -42)):
            for j, w in enumerate((35, 56, 63, 59, 50)):
                p.bar(BLUE, -8, y + 11 - 6 * j, w, 3.2 if j == 0 else 1.8)
            if i == 1:
                saturn(p, -33, y, 12, AQUA)
            else:
                p.disc(AQUA if i == 0 else EMBER, -33, y, 15)
                p.z += 0.03
                p.disc(BLUE if i == 0 else GOLD, -36, y + 2, 11)
    p.write(root, "illustrations")


def decorate(base, cover):
    """Add the boards, page blocks and printing without altering the hinge or collision shapes."""
    for root, side, y, length in ((base, -1, 4.5, 171), (cover, 1, -10, 200)):
        slab(root, "board", (0, y, side * 29.86), (150, length, 3.72), 4, NAVY, 0.65)
        slab(root, "paper", (1, y, side * 14.12), (143, length - 5, 27.76), 2.4, PAPER, 0.4)
        slab(root, "spine", (-70.5, y, side * 15.9), (9, length, 31.7), 3, BLUE, 0.95)
        for i, dy in enumerate((-0.39, -0.34, 0.34, 0.39)):
            box(root, f"foil_{i}", (-74.82, y + dy * length, side * 16), (0.36, 2.2, 27), GOLD)
        inside(root, root == cover)
    front(cover)
