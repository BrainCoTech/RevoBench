"""Generate a compact cooler and two capped drink bottles in millimetres."""

from build_bun_weighing import hull, object_pair
from build_open_fridge import post
from build_precision_weighing import MODELS, box, layer, mm, physx, xform
from cooler_art import decorate
from drink_bottle import bottle
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

PIVOT = (260, 570, 822.5)
WIDTH, HEIGHT = 394, 448


def cabinet(sim):
    case = xform(sim, "/Cabinet", PIVOT)
    UsdPhysics.RigidBodyAPI.Apply(case).CreateKinematicEnabledAttr(True)
    physx(case, "ContactReport", "threshold", 0.0)
    mid = -WIDTH / 2
    for name, p, size in [
        ("floor", (mid, 135, 19), (WIDTH, 270, 38)),
        ("ceiling", (mid, 135, HEIGHT - 10), (WIDTH, 270, 20)),
        ("back", (mid, 260, HEIGHT / 2), (WIDTH, 20, HEIGHT)),
        ("left", (9 - WIDTH, 135, HEIGHT / 2), (18, 270, HEIGHT)),
        ("right", (-9, 135, HEIGHT / 2), (18, 270, HEIGHT)),
    ]:
        box(case, name, p, size, None)


def hinge(sim, door):
    box(door, "front", (-WIDTH / 2, -19, HEIGHT / 2), (WIDTH, 32, HEIGHT - 8), None)
    post(door, "pull", (-287, -87, 236), 11, 234)
    for i, z in enumerate((127, 345)):
        box(door, f"bracket_{i}", (-287, -61, z), (16, 52, 16), None)
    joint = UsdPhysics.RevoluteJoint.Define(sim, "/Hinge")
    joint.CreateBody1Rel().SetTargets([door.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(mm(PIVOT)))
    joint.CreateAxisAttr("Z")
    joint.CreateLowerLimitAttr(0)
    joint.CreateUpperLimitAttr(106)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateStiffnessAttr(0.0)
    drive.CreateDampingAttr(0.011)


def main():
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    material = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    material.CreateStaticFrictionAttr(1.05)
    material.CreateDynamicFrictionAttr(0.87)
    material.CreateRestitutionAttr(0)
    cabinet(sim)
    case = xform(view, "/World/Fridge", PIVOT)
    front, door = object_pair(view, sim, "door", "/Door", PIVOT, 1.85)
    hinge(sim, door)
    decorate(case, front, WIDTH, HEIGHT)
    for name, x in (("orange", -6), ("lime", 103)):
        visual, body = object_pair(
            view, sim, name, "/" + name, (x, PIVOT[1] + 57, PIVOT[2] + 38.25), 0.245
        )
        bottle(visual, name)
        hull(body, "body", [(29, 0), (32, 3), (32, 103), (16, 126)], None)
        hull(body, "neck", [(16, 126), (17, 139), (17, 156)], None)
    view.GetRootLayer().Export(str(MODELS / "fridge_drinks.usdc"))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [Sdf.Reference("./stack_blocks_physics.usdc", "/Table")]
    table.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxContactReportAPI"]))
    Sdf.AttributeSpec(table, "physxContactReport:threshold", Sdf.ValueTypeNames.Float).default = 0.0
    out.Export(str(MODELS / "fridge_drinks_physics.usdc"))


if __name__ == "__main__":
    main()
