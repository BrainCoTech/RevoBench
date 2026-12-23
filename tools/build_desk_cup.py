"""Turn the cup rack scene into a tea service with a removable lid, scoop and tray (mm)."""

from math import cos, pi, sin

from build_bun_weighing import hull, object_pair, slab, surface
from build_marker_capping import CREAM, TABLE, body, solid
from build_precision_weighing import MODELS, box, layer, xform
from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade

OAK = (0.56, 0.265, 0.086)
EDGE = (0.215, 0.071, 0.021)
JADE = (0.033, 0.23, 0.166)
BRASS = (0.88, 0.49, 0.132)


def tea_lid(view, sim):
    pair = object_pair(view, sim, "lid", "/lid", (125, 470, 946), 0.032)
    for i, p in enumerate(pair):
        hull(p, "disc", [(46, -4), (48, -2), (48, 2), (46, 4)], None if i else OAK)
        hull(p, "stem", [(7, 4), (6, 20)], None if i else BRASS)
        handle = xform(p.GetStage(), str(p.GetPath()) + "/handle", (0, 0, 27))
        UsdGeom.Xformable(handle).AddRotateYOp().Set(90)
        solid(handle, "bar", [(7, -23), (9.2, -21), (9.2, 21), (7, 23)], None if i else JADE)
        if not i:
            for sign, name in ((-1, "left"), (1, "right")):
                z = 16 * sign
                solid(handle, name, [(9.3, z - 1), (9.3, z + 1)], BRASS)
    hull(pair[0], "band", [(48.1, -1), (48.1, 1)], EDGE)
    for n, r in enumerate((37, 40)):
        surface(pair[0], f"inlay_{n}", [ring(r, 4.1), ring(r - 1, 4.1)], EDGE, capped=False)


def ring(r, z):
    return [(r * cos(i * pi / 24), r * sin(i * pi / 24), z) for i in range(48)]


def tea_scoop(view, sim):
    pair = body(view, sim, "scoop", (221, 335, TABLE + 9.3), 0.019, 13)
    for i, p in enumerate(pair):
        solid(p, "grip", [(7, -32), (9.2, -30), (9.2, 61), (7, 63)], None if i else JADE)
        solid(p, "stem", [(4, -59), (4, -32)], None if i else BRASS)
        bowl = xform(p.GetStage(), str(p.GetPath()) + "/bowl", (0, 0, -67))
        UsdGeom.Xformable(bowl).AddRotateYOp().Set(-90)
        if i:
            hull(bowl, "bowl", [(10, -9.2), (15, -5), (17, 6)], None)
        else:
            profile = [
                (10, -9.2),
                (13, -7),
                (15, -5),
                (17, 6),
                (16.5, 7),
                (15.5, 7),
                (13, -4),
                (9, -6.5),
            ]
            surface(bowl, "bowl", [ring(*pt) for pt in profile], BRASS)
            for n, z in enumerate((-27, 51, 56)):
                solid(p, f"band_{n}", [(9.25, z), (9.25, z + 2)], BRASS)


def tray(view, sim):
    pair = object_pair(view, sim, "tea_tray", "/tea_tray", (310, 619, TABLE + 0.1), 0.31)
    for name, center, size in [
        ("floor", (0, 0, 4), (216, 194, 8)),
        ("edge_a", (0, -94, 13), (216, 6, 16)),
        ("edge_b", (0, 94, 13), (216, 6, 16)),
        ("edge_c", (-105, 0, 13), (6, 182, 16)),
        ("edge_d", (105, 0, 13), (6, 182, 16)),
        ("partition", (0, 26, 12), (204, 6, 12)),
    ]:
        slab(pair[0], name, center, size, 2.9, CREAM if name == "floor" else JADE, 1)
        box(pair[1], name, center, size, None)
    surface(
        pair[0],
        "seat",
        [[(x, y - 34, z) for x, y, z in ring(r, 8.1)] for r in (54, 52)],
        BRASS,
        capped=False,
    )


def main():
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    mat = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    mat.CreateStaticFrictionAttr(1.0)
    mat.CreateDynamicFrictionAttr(0.86)
    mat.CreateRestitutionAttr(0)
    tea_lid(view, sim)
    tea_scoop(view, sim)
    tray(view, sim)
    view.GetRootLayer().Export(str(MODELS / "desk_cup.usdc"))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    out.subLayerPaths = ["./cup_hang_physics.usdc"]
    out.Export(str(MODELS / "desk_cup_physics.usdc"))


if __name__ == "__main__":
    main()
