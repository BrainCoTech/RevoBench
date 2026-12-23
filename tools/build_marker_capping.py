"""Create a felt-tip marker, a hollow cap and a desktop pen cup in millimetres."""

from math import cos, pi, sin

from build_bun_weighing import hull, object_pair, surface
from build_precision_weighing import MODELS, layer, xform
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

CREAM = (0.91, 0.89, 0.81)
RED = (0.76, 0.014, 0.029)
INK = (0.018, 0.031, 0.060)
CYAN = (0.034, 0.267, 0.306)
TABLE = 822.5
BARREL = (-202, 415, TABLE + 9.3)
CAP = (192, 366, TABLE + 9.3)
CUP = (59, 539, TABLE + 0.1)
N = 16


def body(view, sim, name, pos, mass, yaw=None):
    pair = object_pair(view, sim, name, "/" + name, pos, mass)
    if yaw is None:
        return pair
    turn = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw).GetQuat())
    parts = []
    for p in pair:
        if not p.HasAttribute("xformOp:orient"):
            UsdGeom.Xformable(p).AddOrientOp()
        p.GetAttribute("xformOp:orient").Set(turn)
        sub = xform(p.GetStage(), str(p.GetPath()) + "/shape", (0, 0, 0))
        UsdGeom.Xformable(sub).AddRotateYOp().Set(90)
        parts.append(sub)
    return parts


def ring(r, z, n=N):
    # r is the distance to a flat, so a cap resting on the table cannot roll away.
    return [
        (
            r * cos((i + 0.5) * 2 * pi / n) / cos(pi / n),
            r * sin((i + 0.5) * 2 * pi / n) / cos(pi / n),
            z,
        )
        for i in range(n)
    ]


def solid(root, name, profile, color):
    surface(root, name, [ring(r, z) for r, z in profile], color)


def shell(pair, name, profile, color, n=N):
    # The lumen stays empty. Convex sectors avoid a hull spanning the opening.
    outside = [ring(outer, z, n) for z, outer, inner in profile]
    inside = [ring(inner, z, n) for z, outer, inner in profile]
    loops = outside + inside[::-1] + outside[:1]
    surface(pair[0], name, loops, color, capped=False)
    for i in range(n):
        j = (i + 1) % n
        surface(
            pair[1],
            f"{name}_{i}",
            [[a[i], a[j], b[j], b[i]] for a, b in zip(outside, inside)],
            None,
        )


def bands(root, profile):
    for i, (start, end, tint) in enumerate(profile):
        surface(root, f"band_{i}", [ring(9.24, start), ring(9.24, end)], tint, capped=False)


def flutes(root):
    # Fine vertical ribs stop short of the glazed lip.
    loops = []
    for z, depth in [(11, 0), (13, 0.55), (81, 0.55), (83, 0)]:
        points = []
        for i in range(288):
            angle = i * 2 * pi / 288
            r = 37.5 + 2 * (z - 6) / 86 + 0.03 + depth * (1 + cos(48 * angle)) * 0.5
            points.append((r * cos(angle), r * sin(angle), z))
        loops.append(points)
    surface(root, "ribbing", loops, CYAN, capped=False)


def marker(view, sim):
    visual, collision = body(view, sim, "marker", BARREL, 0.022, -12)
    for p, c in [(visual, CREAM), (collision, None)]:
        solid(p, "barrel", [(8, -79), (9.2, -77.5), (9.2, 60), (8.5, 61)], c)
        solid(p, "nose", [(5.4, 61), (5.4, 72), (4.6, 76)], INK if c else None)
        solid(p, "nib", [(2.8, 76), (2.8, 81), (1.3, 83)], RED if c else None)
    bands(
        visual,
        [
            (-77.5, -67, RED),
            (-65, -64, INK),
            (-52, -14, INK),
            (-14, -10, RED),
            (41, 43, RED),
            (44.5, 46, RED),
            (52, 60, INK),
        ],
    )
    hull(visual, "heel", [(7.7, -79.1), (7.7, -78.8)], RED)
    pair = body(view, sim, "cap", CAP, 0.006, 19)
    for p, c in zip(pair, (RED, None)):
        solid(p, "crown", [(7.4, -24), (9.2, -22), (9.2, -3)], c)
    shell(pair, "tube", [(-3, 9.2, 6.1), (20, 9.2, 6.1)], RED)
    shell(pair, "mouth", [(20, 9.2, 6.1), (24, 9.2, 8.1)], RED)
    bands(pair[0], [(-21.5, -19.5, (0.49, 0.008, 0.016)), (18, 19, CREAM)])
    hull(pair[0], "button", [(5.7, -24.12), (5.7, -23.9)], (0.51, 0.009, 0.02))
    cup = body(view, sim, "cup", CUP, 0.248)
    for p, c in zip(cup, (CYAN, None)):
        hull(p, "foot", [(35, 0), (38, 2), (38, 6)], c, 32)
    shell(cup, "wall", [(6, 37.5, 31), (92, 39.5, 33)], CYAN, 24)
    flutes(cup[0])
    lip = [(31, 6.1), (32.9, 90), (33.8, 92.4), (38.8, 92.4), (39.6, 91.5), (39.6, 87.5)]
    surface(cup[0], "rim", [ring(r, z, 24) for r, z in reversed(lip)], CREAM, capped=False)


def main():
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    mat = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    mat.CreateStaticFrictionAttr(1.0)
    mat.CreateDynamicFrictionAttr(0.86)
    mat.CreateRestitutionAttr(0.0)
    marker(view, sim)
    view.GetRootLayer().Export(str(MODELS / "marker_capping.usdc"))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [Sdf.Reference("./stack_blocks_physics.usdc", "/Table")]
    table.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxContactReportAPI"]))
    Sdf.AttributeSpec(table, "physxContactReport:threshold", Sdf.ValueTypeNames.Float).default = 0.0
    out.Export(str(MODELS / "marker_capping_physics.usdc"))


if __name__ == "__main__":
    main()
