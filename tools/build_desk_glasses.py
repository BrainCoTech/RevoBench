"""Make a felt-lined spectacle case with a shallow entry ramp (usd-core 24.5, mm)."""

from build_bun_weighing import BRASS, PAD, slab
from build_precision_weighing import MODELS, box, layer, physx, xform
from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade

CASE = (0, 335, 822.5)


def main():
    display, sim = layer(), layer()
    display.SetDefaultPrim(UsdGeom.Xform.Define(display, "/World").GetPrim())
    UsdGeom.Xform.Define(display, "/World/Objects")
    grip = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    grip.CreateStaticFrictionAttr(0.8)
    grip.CreateDynamicFrictionAttr(0.7)
    grip.CreateRestitutionAttr(0)

    case = xform(display, "/World/Case", CASE)
    base = xform(sim, "/Case", CASE)
    UsdPhysics.RigidBodyAPI.Apply(base).CreateKinematicEnabledAttr(True)
    physx(base, "ContactReport", "threshold", 0.0)
    slab(case, "shell", (0, 0, 1), (210, 112, 2), 9, PAD, 0.7)
    slab(case, "lining", (0, 0, 2.5), (203, 105, 1), 7, (0.125, 0.315, 0.274), 0.35)
    box(base, "tray", (0, 0, 1.5), (210, 112, 3), None)
    for key, center, size in (
        ("left", (-103, 0, 7), (4, 104, 12)),
        ("front", (0, -54, 7), (208, 4, 12)),
        ("right", (103, 0, 7), (4, 104, 12)),
    ):
        slab(case, key, center, size, 1.9, PAD, 0.7)
        box(base, key, center, size, None)
    # While the bridge is pinched the free temples trail below it.
    # The incline lets the tips slide onto the lining without catching.
    for vis, parent in [(True, case), (False, base)]:
        ramp = box(parent, "slope", (0, 73, 0.6), (210, 35, 1.6), PAD if vis else None)
        ramp.AddRotateXOp().Set(-5)
        ramp.GetXformOpOrderAttr().Set(["xformOp:translate", "xformOp:rotateX", "xformOp:scale"])
    slab(case, "catch", (0, -56, 7), (31, 3, 10), 1.4, BRASS, 0.6)

    display.GetRootLayer().Export(str(MODELS / "desk_glasses.usdc"))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    out.subLayerPaths = ["./fold_glasses_physics.usdc"]
    out.Export(str(MODELS / "desk_glasses_physics.usdc"))


if __name__ == "__main__":
    main()
