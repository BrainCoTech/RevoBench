"""Make a desktop organizer, block eraser and pocket stapler (usd-core 24.5, mm)."""

from build_bun_weighing import object_pair, slab
from build_precision_weighing import MODELS, box, layer, physx, xform
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

OAK = (0.50, 0.254, 0.123)
WALNUT = (0.215, 0.082, 0.035)
FELT = (0.026, 0.137, 0.137)
PINE = (0.055, 0.276, 0.267)
BRASS = (0.885, 0.492, 0.124)
IVORY = (0.93, 0.884, 0.771)
BLUE = (0.039, 0.18, 0.52)
CORAL = (0.87, 0.091, 0.042)
STEEL = (0.49, 0.555, 0.624)
INK = (0.022, 0.035, 0.062)
FRONT = (0, 560, 840)


def part(pair, name, center, size, tint, radius=3):
    slab(pair[0], name, center, size, radius, tint, min(1.25, 0.2 * min(size)))
    box(pair[1], name, center, size, None)


def cabinet(view, sim):
    case = xform(view, "/World/Cabinet", FRONT), xform(sim, "/Cabinet", FRONT)
    UsdPhysics.RigidBodyAPI.Apply(case[1]).CreateKinematicEnabledAttr(True)
    physx(case[1], "ContactReport", "threshold", 0.0)
    part(case, "bottom", (0, 114, -11.5), (332, 222, 12), WALNUT)
    part(case, "top", (0, 114, 90), (332, 222, 16), OAK, 8)
    part(case, "back", (0, 219, 38), (308, 12, 88), WALNUT)
    for sign, name in ((-1, "left"), (1, "right")):
        part(case, name, (sign * 160, 114, 38), (12, 222, 88), OAK)
        part(case, name + "_rail", (sign * 147, 114, 80), (14, 222, 4), WALNUT)
    tray = object_pair(view, sim, "drawer", "/drawer", FRONT, 0.52)
    UsdGeom.Xformable(tray[1]).AddOrientOp().Set(Gf.Quatf(1))
    part(tray, "floor", (0, 104, 0), (300, 192, 8), FELT)
    part(tray, "fascia", (0, 3, 35), (303, 12, 78), PINE, 4)
    part(tray, "rear", (0, 196, 29), (300, 8, 50), OAK)
    part(tray, "divider", (0, 100, 18), (6, 184, 28), OAK)
    for sign, name in ((-1, "left"), (1, "right")):
        part(tray, name, (sign * 146, 100, 26), (8, 184, 44), OAK)
        part(tray, name + "_mount", (sign * 60, -33, 54), (11, 62, 14), BRASS)
    part(tray, "handle", (0, -70, 54), (136, 16, 20), BRASS, 6)
    # A passive rail limits travel. The tool and objects move by contact alone.
    rail = UsdPhysics.PrismaticJoint.Define(sim, "/slide")
    rail.CreateBody0Rel().SetTargets(["/Cabinet"])
    rail.CreateBody1Rel().SetTargets(["/drawer"])
    rail.CreateAxisAttr("Y")
    rail.CreateLowerLimitAttr(-0.18)
    rail.CreateUpperLimitAttr(0)
    drive = UsdPhysics.DriveAPI.Apply(rail.GetPrim(), "linear")
    drive.CreateStiffnessAttr(0)
    drive.CreateDampingAttr(9)


def stationery(view, sim):
    eraser = object_pair(view, sim, "eraser", "/eraser", (-221, 391, 837), 0.046)
    stapler = object_pair(view, sim, "pocket_stapler", "/pocket_stapler", (244, 493, 849), 0.113)
    for pair, angle in ((eraser, -11), (stapler, 8)):
        turn = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), angle).GetQuat())
        pair[0].GetAttribute("xformOp:orient").Set(turn)
        UsdGeom.Xformable(pair[1]).AddOrientOp().Set(turn)

    part(eraser, "rubber", (0, 0, 0), (73, 46, 28), IVORY, 6)
    slab(eraser[0], "wrapper", (-5, 0, 0), (42, 46.3, 28.3), 2, BLUE, 0.85)
    for i in range(3):
        box(eraser[0], f"stripe{i}", (5 + 3 * i, 0, 14.2), (1.5, 43, 0.2), IVORY)
    for i, length in enumerate((17, 12, 15)):
        box(eraser[0], f"line{i}", (-18, 7 - 4 * i, 14.2), (2, length, 0.2), IVORY)

    part(stapler, "foot", (0, 0, -21), (110, 46, 10), INK, 6)
    part(stapler, "base", (0, 0, -14), (108, 44, 4), STEEL)
    part(stapler, "anvil", (-36, 0, -10), (21, 28, 4), INK)
    part(stapler, "pivot", (38, 0, 0), (25, 40, 26), INK)
    part(stapler, "magazine", (0, 0, 1), (99, 36, 9), STEEL)
    part(stapler, "cap", (0, 0, 15.5), (110, 46, 21), CORAL, 10)
    for i in range(5):
        slab(stapler[0], f"groove{i}", (23 + 4 * i, 0, 26), (2, 28, 0.8), 1, WALNUT, 0.2)
    for side, name in ((-1, "a"), (1, "b")):
        rivet = UsdGeom.Cylinder.Define(view, stapler[0].GetPath().AppendChild("rivet_" + name))
        rivet.CreateAxisAttr("Y")
        rivet.CreateRadiusAttr(0.005)
        rivet.CreateHeightAttr(0.003)
        rivet.CreateDisplayColorAttr([STEEL])
        rivet.AddTranslateOp().Set((0.038, side * 0.02, -0.005))


def main():
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    mat = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    mat.CreateStaticFrictionAttr(1.0)
    mat.CreateDynamicFrictionAttr(0.85)
    mat.CreateRestitutionAttr(0)
    cabinet(view, sim)
    stationery(view, sim)

    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [Sdf.Reference("./stack_blocks_physics.usdc", "/Table")]
    # Keep the Real2Sim paper and bin meshes and their own contact materials.
    props = (
        ("paper_ball_2", "crumpled_paper_ball", (125, 385, 845), 20),
        ("desktop_canister", "desktop_canister", (435, 455, 822.5), 0),
    )
    for name, _, xyz, yaw in props:
        obj = xform(view, "/World/Objects/" + name, xyz)
        turn = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw).GetQuat())
        UsdGeom.Xformable(obj).AddOrientOp().Set(turn)
        UsdGeom.Xform.Define(view, obj.GetPath().AppendChild("Model"))

        body = Sdf.CreatePrimInLayer(out, "/" + name)
        body.specifier = Sdf.SpecifierDef
        body.referenceList.prependedItems = [
            Sdf.Reference("./real2sim_desk_tidy_physics.usdc", "/" + name)
        ]
        Sdf.AttributeSpec(
            body, "xformOp:translate", Sdf.ValueTypeNames.Double3
        ).default = obj.GetAttribute("xformOp:translate").Get()
        Sdf.AttributeSpec(body, "xformOp:orient", Sdf.ValueTypeNames.Quatf).default = turn
    display = Sdf.Layer.CreateAnonymous()
    display.TransferContent(view.GetRootLayer())
    for name, model, _, _ in props:
        mesh = display.GetPrimAtPath(f"/World/Objects/{name}/Model")
        mesh.referenceList.prependedItems = [Sdf.Reference(f"./{model}.usdc")]
    display.Export(str(MODELS / "desk_drawer.usdc"))
    out.Export(str(MODELS / "desk_drawer_physics.usdc"))


if __name__ == "__main__":
    main()
