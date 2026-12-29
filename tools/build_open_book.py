"""Build the desk shelf and a freely moving, passively hinged book (mm)."""

from book_art import GOLD, HALF, PAPER, section
from build_bun_weighing import slab
from build_common import MODELS, box, layer, physx, xform
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

WOOD = (0.35, 0.155, 0.065)
TRIM = (0.17, 0.06, 0.02)


def shelf(root, visual):
    def part(name, center, size, tint=WOOD):
        slab(root, name, center, size, 4, tint if visual else None)

    part("floor", (0, 30, 12.5), (790, 180, 25))
    part("back", (0, 113, 52), (790, 14, 54))
    if visual:
        for y in (-60, 120):
            box(root, f"trim_{y + 60}", (0, y, 8), (783, 0.5, 3), TRIM)

    colors = [(0.52, 0.07, 0.03), (0.03, 0.23, 0.22), (0.90, 0.45, 0.08), (0.06, 0.12, 0.28)]
    for side, sign in enumerate((-1, 1)):
        for x in (284, 388):
            part(f"end_{side}_{x}", (sign * x, 30, 108), (14, 180, 166))
        # Fixed reference volumes in the two side compartments. Only the middle book moves.
        for i, height in enumerate((153, 177, 155, 166)):
            key = f"volume_{side}_{i}"
            x = sign * (303 + i * 22)
            h = height + (12 - 7 * i) * side
            part(key, (x, 26, 25 + h / 2), (21, 152, h), colors[(i + 2 * side) % 4])
            if visual:
                box(root, key + "_pages", (x, 24, 25 + h), (16, 144, 0.5), PAPER)
                for j, z in enumerate((38, 43, h - 8, h + 8)):
                    box(root, key + f"_band_{j}", (x, 102, z), (16, 0.5, 1.6), GOLD)


def main():
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    material = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    material.CreateStaticFrictionAttr(0.85)
    material.CreateDynamicFrictionAttr(0.75)
    material.CreateRestitutionAttr(0)
    turn = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), 8).GetQuat())
    for stage, path in [(view, "/World/Shelf"), (sim, "/Shelf")]:
        rack = xform(stage, path, (0, 550, 822.5))
        UsdGeom.Xformable(rack).AddOrientOp().Set(turn)
        if stage == sim:
            UsdPhysics.RigidBodyAPI.Apply(rack).CreateKinematicEnabledAttr(True)
            physx(rack, "ContactReport", "threshold", 0.0)
        shelf(rack, stage == view)

    for name, side in (("book", -1), ("cover", 1)):
        for stage, prefix in ((view, "/World/Objects/"), (sim, "/")):
            body = xform(stage, prefix + name, (0, 550, 847.65 + HALF))
            UsdGeom.Xformable(body).AddOrientOp().Set(turn)
            section(body, stage == view, side)

    # Center the limits on the upright page. The spine has damping but no restoring torque.
    joint = UsdPhysics.RevoluteJoint.Define(sim, "/spine")
    joint.CreateBody0Rel().SetTargets(["/book"])
    joint.CreateBody1Rel().SetTargets(["/cover"])
    joint.CreateLocalPos0Attr(Gf.Vec3f(-0.075, 0, 0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(-0.075, 0, 0))
    joint.CreateAxisAttr("Y")
    joint.CreateLocalRot1Attr(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 1, 0), 90).GetQuat()))
    joint.CreateLowerLimitAttr(-90)
    joint.CreateUpperLimitAttr(90)
    hinge = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    hinge.CreateStiffnessAttr(0.0)
    hinge.CreateDampingAttr(0.00055)

    view.GetRootLayer().Export(str(MODELS / "open_book.usdc"))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [Sdf.Reference("./stack_blocks_physics.usdc", "/Table")]
    table.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxContactReportAPI"]))
    Sdf.AttributeSpec(table, "physxContactReport:threshold", Sdf.ValueTypeNames.Float).default = 0.0
    out.Export(str(MODELS / "open_book_physics.usdc"))


if __name__ == "__main__":
    main()
