"""Build a loose marker, three capped pens and a matching desktop caddy (usd-core 24.5, mm)."""

from build_bun_weighing import object_pair, slab, surface
from build_marker_capping import (
    CREAM,
    INK,
    TABLE,
    bands,
    body,
    marker,
    ring,
    shell,
    solid,
)
from build_precision_weighing import MODELS, box, layer, xform
from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade

PENS = (
    ("blue_pen", 90, 289, -15, (0.026, 0.26, 0.75)),
    ("amber_pen", 53, 387, 12, (0.97, 0.37, 0.028)),
    ("green_pen", 232, 451, 4, (0.02, 0.48, 0.29)),
)
WOOD = (0.46, 0.23, 0.092)


def pen(view, sim, name, x, y, yaw, color):
    pair = body(view, sim, name, (x, y, TABLE + 9.3), 0.022, yaw)
    for part, tint in zip(pair, (color, None)):
        solid(part, "barrel", [(7.5, -90.7), (9.2, -89), (9.2, 82), (7.5, 84)], tint)
    visual = pair[0]
    bands(
        visual,
        [
            (-87, -83, INK),
            (-44, -41, CREAM),
            (-39, -38, INK),
            (-37, -8, INK),
            (45, 46, CREAM),
            (47, 76, CREAM),
            (78, 81, INK),
        ],
    )
    solid(visual, "end", [(6.4, 83.9), (6.2, 86.2), (5.2, 87)], CREAM)
    for i in range(5):
        bands_start = -35 + i * 5.5
        solid(visual, f"grip_{i}", [(9.26, bands_start), (9.26, bands_start + 0.6)], color)


def main():
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    mat = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    mat.CreateStaticFrictionAttr(1.0)
    mat.CreateDynamicFrictionAttr(0.86)
    mat.CreateRestitutionAttr(0.0)
    marker(view, sim)
    # The three hollow wells and the wooden plinth form one free-standing organizer.
    tray = object_pair(view, sim, "caddy", "/caddy", (225, 560, TABLE + 0.1), 0.46)
    slab(tray[0], "base", (0, 0, 5), (239, 76, 10), 11, WOOD)
    box(tray[1], "base", (0, 0, 5), (239, 76, 10), None)
    for i, spec in enumerate(PENS):
        pen(view, sim, *spec)
        pair = [
            xform(root.GetStage(), f"{root.GetPath()}/well_{i}", ((i - 1) * 81, 0, 10))
            for root in tray
        ]
        shell(pair, "sleeve", [(0, 31, 24), (84, 31, 24)], CREAM)
        shell(pair, "collar", [(84, 31, 24), (94, 32, 26)], spec[-1])
        surface(pair[0], "trim", [ring(31.1, 6), ring(31.1, 13)], spec[-1], capped=False)
    view.GetRootLayer().Export(str(MODELS / "desk_pens.usdc"))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [
        Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
    ]
    table.SetInfo(
        "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxContactReportAPI"])
    )
    Sdf.AttributeSpec(
        table, "physxContactReport:threshold", Sdf.ValueTypeNames.Float
    ).default = 0.0
    out.Export(str(MODELS / "desk_pens_physics.usdc"))


if __name__ == "__main__":
    main()
