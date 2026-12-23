"""Author the bakery counter and two-piece spring tongs in millimetres with usd-core 24.5."""

from itertools import pairwise
from math import cos, exp, pi, sin
from random import Random

from build_bun_weighing import bar, block, hull, joint, object_pair, pin, slab, surface
from build_precision_weighing import MODELS, box, layer, xform
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

STEEL = (0.49, 0.55, 0.56)
EDGE = (0.022, 0.161, 0.17)
COPPER = (0.68, 0.28, 0.072)
WALNUT = (0.235, 0.069, 0.022)
WOOD = (0.58, 0.275, 0.10)
RUBBER = (0.032, 0.061, 0.065)
GOLD = (0.88, 0.355, 0.065)
RACK = (285, 510, 1104.5)
BOARD = (96, 525, 844)
TRAY = (-109, 525, 841)
PROFILE = [(23, 0), (28, 5), (32, 14), (32, 23), (28, 33), (19, 40), (6, 44)]


def crust(root, seeded):
    """Sample the same profile as the collision hull, scoring only the crown."""
    rng = Random(501 + seeded)
    loops, colors = [], []
    rings = PROFILE + [(0.05, 44.4)]
    for (ra, za), (rb, zb) in pairwise(rings):
        steps = 2 * max(abs(za - zb), abs(ra - rb))
        for k in range(int(steps)):
            t = k / steps
            r, z = ra + (rb - ra) * t, za + (zb - za) * t
            ring = []
            for j in range(176):
                a = j * 2 * pi / 176
                x, y = r * cos(a), 1.74 * r * sin(a)
                depth = 0
                if z > 29:
                    # Three slanted cuts with raised, toasted edges.
                    offset = min(abs(y - 0.53 * x - c) for c in (-26, 0, 26))
                    d = (x / 20) ** 4 + (offset / 5.1) ** 2
                    depth = exp(-d)
                noise = 0.16 * sin(1.2 * x + 0.64 * y) + rng.uniform(-0.15, 0.15)
                ring.append(
                    (x, y, z + min(1, z / 12) * (noise - 3.1 * depth + 4 * depth * (1 - depth)))
                )
                toast = (
                    0.68 + 0.32 * sin(z * pi / 47) + 0.055 * sin(0.37 * x - 0.2 * y) + noise * 0.32
                )
                shade = (0.62, 0.206, 0.036) if seeded else GOLD
                crumb = (0.99, 0.675, 0.275)
                blend = min(1, depth * 1.58)
                colors.append(
                    tuple(v * toast * (1 - blend) + w * blend for v, w in zip(shade, crumb))
                )
            loops.append(ring)
    mesh = surface(root, "crust", loops, GOLD)
    color = mesh.GetDisplayColorPrimvar()
    color.SetInterpolation(UsdGeom.Tokens.vertex)
    color.Set(colors)
    if seeded:
        # Place sesame on the uncut slopes, following the local normal.
        for i in range(85):
            a = rng.uniform(0, 2 * pi)
            r = rng.uniform(7, 26)
            x, y = r * cos(a), 1.74 * r * sin(a)
            if min(abs(y - 0.53 * x - c) for c in (-26, 0, 26)) < 7 and abs(x) < 20:
                continue
            slope = 4 / 13 if r < 19 else 7 / 9
            z = 40 + (19 - r) * slope
            seed = UsdGeom.Sphere.Define(root.GetStage(), root.GetPath().AppendChild(f"sesame_{i}"))
            seed.CreateRadiusAttr(0.001)
            seed.AddTranslateOp().Set(Gf.Vec3d(x, y, z + 0.27) / 1000)
            up = Gf.Vec3d(0, 0, 1)
            normal = Gf.Vec3d(slope * cos(a), slope * sin(a) / 1.74, 1)
            seed.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(up, normal).GetQuat()))
            seed.AddRotateZOp().Set(rng.uniform(0, 180))
            seed.AddScaleOp().Set(Gf.Vec3f(0.78, 1.65, 0.5))
            seed.CreateDisplayColorAttr([(0.96, 0.716, 0.39)])


def tool(view, sim):
    UsdGeom.Xform.Define(sim, "/Tongs")
    arms = []
    for s, side in ((1, "palm"), (-1, "fingers")):
        arm = object_pair(view, sim, side + "_arm", "/Tongs/" + side, RACK, 0.057)
        arms.append(arm)
        bar(arm, "shoulder", (s * 3, 0), (s * 16, -23), 4, 18, STEEL)
        bar(arm, "spine", (s * 16, -21), (s * 16, -121), 4, 19, STEEL)
        for p, color in zip(arm, (WALNUT, None)):
            shape = xform(p.GetStage(), str(p.GetPath()) + "/grip", (s * 16, 0, 0))
            body = hull(shape, "inlay", [(5, -121), (7, -117), (7, -23), (5, -20)], color, 20)
            UsdGeom.Xformable(body).AddScaleOp().Set(Gf.Vec3f(1, 1.95, 1))
        bar(arm, "shaft", (s * 16, -118), (s * 47, -219), 4, 18, STEEL)
        bar(arm, "blade", (s * 47, -217), (s * 48, -257), 4.2, 38, STEEL)
        block(arm, "face", (s * 44, 0, -245), (9, 41, 27), RUBBER, -s * 3.5)
        block(arm, "toe", (s * 42, 0, -258), (10, 41, 3), RUBBER)
        for k in (33, 109):
            pin(arm[0], f"rivet_{k}", (s * 16, 0, -k), 1.9, 27.8, COPPER)
        for i in range(5):
            pin(arm[0], f"rib_{i}", (s * (40 - 0.31 * i), 0, -234 - 5 * i), 0.98, 41.2, RUBBER)
    head = arms[0][0]
    pin(head, "pivot", (0, 0, 0), 6.5, 22, STEEL)
    pin(head, "washer", (0, 0, 0), 4.9, 23, RUBBER)
    pin(head, "rivet", (0, 0, 0), 3.8, 24, COPPER)
    for i in range(5):
        pin(head, f"coil_{i}", (0, i * 3.6 - 7.2, 0), 7.2, 2.7, EDGE)
    owner = arms[0][1]
    UsdPhysics.ArticulationRootAPI.Apply(owner)
    joint(
        UsdPhysics.RevoluteJoint.Define(sim, "/Tongs/hinge"),
        owner,
        arms[1][1],
        (0, 0, 0),
        "Y",
        (-12.5, 0.0),
        1.75 * pi / 180,
        0.036 * pi / 180,
        12.0,
    )


def counter(view, sim):
    frame = (xform(view, "/World/Counter", (0, 0, 0)), xform(sim, "/Counter", (0, 0, 0)))
    x, y, _ = RACK
    decor, static = frame
    box(static, "stand", (x, y, 833.75), (132, 99, 22.5), None)
    slab(decor, "stand", (x, y, 833.75), (132, 99, 22.5), 14, WALNUT, 3)
    slab(decor, "mat", (x, y, 844.68), (120, 69, 1), 9, EDGE, 0.35)
    for s, side in ((1, "a"), (-1, "b")):
        block(frame, "stop_" + side, (x + s * 55, y, 851), (6, 50, 12), WALNUT)
        block(frame, "end_" + side, (x, y + s * 26, 851), (108, 6, 12), WALNUT)
    for name, (x, y, z) in (("board", BOARD), ("tray", TRAY)):
        box(static, name, (x, y, (822.5 + z) / 2), (172, 302, z - 822.5), None)
    x, y, z = BOARD
    slab(decor, "board", (x, y, 833), (172, 302, 21), 15, WOOD, 3)
    for i in range(9):
        light = (1, 0.85, 0.96, 0.92, 1.08)[i % 5]
        slab(
            decor,
            f"stave_{i}",
            (x + 17 * (i - 4), y, z - 0.4),
            (16.96, 282, 0.8),
            3,
            tuple(c * light for c in WOOD),
            0.17,
        )
    x, y, z = TRAY
    slab(decor, "tray", (x, y, 831.5), (172, 302, 18), 16, EDGE, 3)
    slab(decor, "paper", (x, y, z - 0.37), (148, 278, 0.74), 8, (0.94, 0.825, 0.63), 0.32)
    for s, side in ((1, "a"), (-1, "b")):
        for name, center, size in (
            ("side", (x + s * 81, y, z + 2), (8, 278, 6)),
            ("end", (x, y + s * 146, z + 2), (148, 8, 6)),
        ):
            box(static, name + side, center, size, None)
            slab(decor, name + side, center, size, 4, EDGE, 2)
    for i, yy in enumerate((458, 592)):
        pair = object_pair(
            view,
            sim,
            "loaf_" + str(i + 1),
            "/loaf_" + str(i + 1),
            (BOARD[0], yy, BOARD[2] + 0.15),
            0.038,
        )
        crust(pair[0], seeded=i == 1)
        shape = hull(pair[1], "roll", PROFILE, None, 32)
        UsdGeom.Xformable(shape).AddScaleOp().Set(Gf.Vec3f(1, 1.74, 1))


def main():
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    mat = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    mat.CreateStaticFrictionAttr(1.0)
    mat.CreateDynamicFrictionAttr(0.9)
    mat.CreateRestitutionAttr(0.0)
    tool(view, sim)
    counter(view, sim)
    view.GetRootLayer().Export(str(MODELS / "bakery_tongs.usdc"))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [Sdf.Reference("./stack_blocks_physics.usdc", "/Table")]
    out.Export(str(MODELS / "bakery_tongs_physics.usdc"))


if __name__ == "__main__":
    main()
