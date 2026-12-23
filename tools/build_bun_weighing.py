"""Generate the kitchen scale, steamed buns and spring tongs in millimetres (usd-core 24.5)."""

from math import atan2, cos, degrees, hypot, pi, sin

from build_precision_weighing import (
    INK,
    MODELS,
    STEEL,
    WHITE,
    box,
    collision,
    display,
    layer,
    mm,
    rigid,
    slide,
    xform,
)
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

JADE = (0.022, 0.32, 0.31)
BRASS = (0.93, 0.49, 0.17)
PAD = (0.035, 0.085, 0.113)
IVORY = (1.0, 0.873, 0.645)
ORIGIN = (300, 510, 973.55)
BALANCE = (-48, 530, 874.5)
TRAY = (130, 530, 836.5)


def orient(prim):
    UsdGeom.Xformable(prim).AddOrientOp().Set(Gf.Quatf(1))
    return prim


def hull(root, name, rings, color, n=32):
    """Closed solid of revolution with a flat base and flat crown."""
    loops = [
        [(r * cos(i * 2 * pi / n), r * sin(i * 2 * pi / n), z) for i in range(n)] for r, z in rings
    ]
    return surface(root, name, loops, color)


def surface(root, name, loops, color, capped=True):
    mesh = UsdGeom.Mesh.Define(root.GetStage(), root.GetPath().AppendChild(name))
    n = len(loops[0])
    points = [mm(p) for ring in loops for p in ring]
    faces = [list(reversed(range(n)))]
    for j in range(len(loops) - 1):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            faces.append((a, b, b + n, a + n))
    faces.append(list(range(len(points) - n, len(points))))
    if not capped:
        faces = faces[1:-1]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    if color:
        mesh.CreateDisplayColorAttr([color])
    else:
        collision(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    return mesh


def slab(root, name, center, size, radius, color, bevel=1.5):
    x, y, z = center
    a, b, h = (d / 2 for d in size)
    loops = []
    for dz, shrink in ((-h, bevel), (-h + bevel, 0), (h - bevel, 0), (h, bevel)):
        r = radius - shrink
        ring = []
        for j, (u, v) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for k in range(9):
                theta = (j + k / 8) * pi / 2
                ring.append(
                    (
                        x + u * (a - radius) + r * cos(theta),
                        y + v * (b - radius) + r * sin(theta),
                        z + dz,
                    )
                )
        loops.append(ring)
    return surface(root, name, loops, color)


def steamed_bun(root, h, seed):
    # Rounded dough with shallow pinched folds in the crown.
    loops = []
    for r, z, dip in [
        (14, 0, 0),
        (17, 0.5, 0),
        (20, 4, 0),
        (21, 9, 0),
        (21, 17 + h, 0),
        (20, 22 + h, 0.4),
        (17.5, 26.5 + h, 1),
        (13, 30 + h, 1.6),
        (8, 32 + h, 2.2),
        (4.5, 32.5 + h, 1.7),
        (2, 30.5 + h, 0.4),
        (1, 29.5 + h, 0),
    ]:
        ring = []
        for k in range(96):
            t = k * 2 * pi / 96
            d = dip * (0.5 + 0.5 * cos(11 * t + seed + 0.23 * r)) ** 3
            radius = r - d * 0.58
            ring.append((radius * cos(t), radius * sin(t), z - d))
        loops.append(ring)
    bun = surface(root, "bun", loops, IVORY)
    bun.GetSubdivisionSchemeAttr().Set("catmullClark")


def pin(root, name, xyz, radius, length, color):
    part = UsdGeom.Cylinder.Define(root.GetStage(), root.GetPath().AppendChild(name))
    part.AddTranslateOp().Set(mm(xyz))
    part.CreateRadiusAttr(radius / 1000)
    part.CreateHeightAttr(length / 1000)
    part.CreateAxisAttr("Y")
    part.CreateDisplayColorAttr([color])


def block(pair, name, center, size, color, angle=0):
    for root, paint in zip(pair, (color, None)):
        if angle:
            root = xform(root.GetStage(), str(root.GetPath()) + "/" + name, center)
            UsdGeom.Xformable(root).AddRotateYOp().Set(angle)
            box(root, "solid", (0, 0, 0), size, paint)
        else:
            box(root, name, center, size, paint)


def bar(pair, name, a, b, width, depth, color):
    dx, dz = b[0] - a[0], b[1] - a[1]
    block(
        pair,
        name,
        ((a[0] + b[0]) / 2, 0, (a[1] + b[1]) / 2),
        (width, depth, hypot(dx, dz)),
        color,
        degrees(atan2(dx, dz)),
    )


def object_pair(view, sim, name, path, pos, mass):
    obj = orient(xform(view, "/World/Objects/" + name, pos))
    body = xform(sim, path, pos)
    rigid(body, mass)
    body.AddAppliedSchema("PhysxContactReportAPI")
    body.CreateAttribute(
        "physxContactReport:threshold", Sdf.ValueTypeNames.Float, custom=False
    ).Set(0.0)
    return obj, body


def joint(j, base, link, anchor, axis, limits, k, d, rest=0):
    j.CreateBody0Rel().SetTargets([base.GetPath()])
    j.CreateBody1Rel().SetTargets([link.GetPath()])
    j.CreateLocalPos0Attr(Gf.Vec3f(mm(anchor)))
    j.CreateLocalPos1Attr(Gf.Vec3f(0))
    j.CreateAxisAttr(axis)
    j.CreateLowerLimitAttr(limits[0])
    j.CreateUpperLimitAttr(limits[1])
    kind = "angular" if axis == "Y" else "linear"
    drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), kind)
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(k)
    drive.CreateDampingAttr(d)
    drive.CreateTargetPositionAttr(rest)


def tool(view, sim):
    # A free articulation. A guided thumb press bears on both bell cranks.
    UsdGeom.Xform.Define(sim, "/Tongs")
    x, y, z = ORIGIN
    handle = object_pair(view, sim, "handle", "/Tongs/handle", ORIGIN, 0.11)
    base = handle[1]
    UsdPhysics.ArticulationRootAPI.Apply(base)
    base.AddAppliedSchema("PhysxArticulationAPI")
    base.CreateAttribute(
        "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, custom=False
    ).Set(True)
    for root, paint in zip(handle, (JADE, None)):
        hull(root, "grip", [(18.5, 4), (18.5, 138)], paint)
        hull(root, "collar", [(28, 0), (28, 6), (20, 10)], BRASS if paint else None)
        hull(root, "guard", [(24, 132), (24, 138)], BRASS if paint else None)
        hull(root, "neck", [(11, -12), (11, 0)], STEEL if paint else None)
    # Yoke guide and hinge pin are part of the fixed fork.
    for sign, side in ((-1, "back"), (1, "front")):
        block(handle, side, (0, sign * 11, -23), (10, 4, 33), STEEL)
    pin(handle[0], "axle", (0, 0, -36), 6.5, 30, BRASS)
    pin(handle[0], "bolt", (0, 0, -36), 3, 31, INK)
    for i in range(5):
        hull(handle[0], f"band{i}", [(18.7, 30 + i * 20), (18.7, 32 + i * 20)], PAD)
    press = object_pair(view, sim, "thumb_press", "/Tongs/press", ORIGIN, 0.027)
    for root, paint in zip(press, (BRASS, None)):
        hull(root, "button", [(20, 148), (20, 160)], paint)
        hull(root, "stem", [(7, 137), (7, 148)], STEEL if paint else None)
    hull(press[0], "thumb_pad", [(17.5, 159.8), (16.5, 161)], JADE)
    block(press, "rod", (0, 0, -11), (7, 7, 21), STEEL)
    block(press, "yoke", (0, 0, -17), (66, 12, 5), JADE)
    joint(
        UsdPhysics.PrismaticJoint.Define(sim, "/Tongs/stroke"),
        base,
        press[1],
        (0, 0, 0),
        "Z",
        (-0.010, 0.0),
        130.0,
        4.0,
    )
    for sign, side in ((-1, "left"), (1, "right")):
        block(press, side, (sign * 27, 0, -25.5), (12, 12, 12), JADE)
        jaw = object_pair(view, sim, side + "_jaw", "/Tongs/" + side, (x, y, z - 36), 0.022)
        # Both jaws share the pivot. The spring rest lies beyond the opening stop.
        limits = (0.0, 17.0) if sign > 0 else (-17.0, 0.0)
        joint(
            UsdPhysics.RevoluteJoint.Define(sim, "/Tongs/" + side + "_pin"),
            base,
            jaw[1],
            (0, 0, -36),
            "Y",
            limits,
            0.035 * pi / 180,
            0.0025 * pi / 180,
            -sign * 13.0,
        )
        pin(jaw[0], "knuckle", (sign * 5.5, 0, 0), 4, 12, STEEL)
        block(jaw, "crank", (sign * 16.5, 0, 0), (25, 11, 5), STEEL)
        for root, paint in zip(jaw, (BRASS, None)):
            ball = UsdGeom.Sphere.Define(root.GetStage(), root.GetPath().AppendChild("follower"))
            ball.AddTranslateOp().Set(mm((sign * 27, 0, 0)))
            ball.CreateRadiusAttr(0.004)
            if paint:
                ball.CreateDisplayColorAttr([paint])
            else:
                collision(ball.GetPrim())
        bar(jaw, "beam", (sign * 7, 0), (sign * 40, -72), 7, 12, STEEL)
        bar(jaw, "blade", (sign * 40, -70), (sign * 43, -95), 5, 25, JADE)
        for root, tint in zip(jaw, (PAD, None)):
            pad = xform(root.GetStage(), str(root.GetPath()) + "/pad", (sign * 38, 0, -86))
            UsdGeom.Xformable(pad).AddRotateYOp().Set(-sign * 9.0)
            for k, dy in enumerate((-1, 1)):
                axis = xform(
                    root.GetStage(),
                    str(pad.GetPath()) + f"/face{k}",
                    (-1.5 * sign, 8.7 * dy, 0),
                )
                UsdGeom.Xformable(axis).AddRotateZOp().Set(24.0 * dy * sign)
                box(axis, "rib", (0, 0, 0), (6.5, 18.6, 19), tint)
                box(axis, "edge", (-4.5 * sign, 0, -9.5), (4.5, 17, 2.8), tint)


def main():
    visual, sim = layer(), layer()
    visual.SetDefaultPrim(UsdGeom.Xform.Define(visual, "/World").GetPrim())
    UsdGeom.Xform.Define(visual, "/World/Objects")
    material = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    material.CreateStaticFrictionAttr(1.0)
    material.CreateDynamicFrictionAttr(0.9)
    material.CreateRestitutionAttr(0.0)
    root = UsdGeom.Xform.Define(sim, "/Balance").GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    base = xform(sim, "/Balance/base", (0, 0, 0))
    rigid(base, 4.0)
    UsdPhysics.FixedJoint.Define(sim, "/Balance/mount").CreateBody1Rel().SetTargets(
        [base.GetPath()]
    )
    frame = xform(visual, "/World/Frame", (0, 0, 0)), base
    x, y, z = ORIGIN
    box(base, "rack", (x, y, 828.5), (116, 91, 12), None)
    slab(frame[0], "rack", (x, y, 828.5), (116, 91, 12), 14, JADE)
    for sign, side in ((-1, "back"), (1, "front")):
        block(frame, side + "_post", (x, y + sign * 31, 902.5), (28, 11, 136), STEEL)
        block(frame, side + "_rest", (x, y + sign * 31, 969.5), (35, 18, 8), BRASS)
    tool(visual, sim)
    x, y, z = TRAY
    # A shallow, rimmed serving plate. Its contact surface is level.
    box(base, "platter", (x, y, z - 7), (128, 278, 14), None)
    slab(frame[0], "foot", (x, y, z - 10), (114, 264, 8), 43, JADE)
    slab(frame[0], "platter", (x, y, z - 6.7), (128, 278, 12), 47, JADE, 4)
    slab(frame[0], "glaze", (x, y, z - 1), (122, 272, 2), 44, (0.09, 0.48, 0.44), 0.8)
    for sign, side in ((-1, "a"), (1, "b")):
        box(base, "rim_" + side, (x + sign * 61, y, z + 2), (6, 278, 6), None)
        box(base, "end_" + side, (x, y + sign * 136, z + 2), (116, 6, 6), None)
    # Follow the rounded edge with a raised ceramic rim.
    loops = []
    for r, dz in ((47, -3), (47, 3), (45, 5), (43, 5), (41, 3), (40, -0.4)):
        ring = []
        for j, (u, v) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for k in range(13):
                a = (j + k / 12) * pi / 2
                ring.append((x + u * 17 + r * cos(a), y + v * 92 + r * sin(a), z + dz))
        loops.append(ring)
    surface(frame[0], "rim", loops, JADE, False)
    for i, mass in enumerate((12, 12, 12, 14)):
        bun = object_pair(
            visual,
            sim,
            "bun_" + str(i + 1),
            "/bun_" + str(i + 1),
            (x, y - 96 + 64 * i, z + 0.1),
            mass / 1000,
        )
        h = 2 if i == 3 else 0
        steamed_bun(bun[0], h, i)
        hull(
            bun[1],
            "bun",
            [
                (15, 0),
                (18, 1),
                (20, 4),
                (21, 9),
                (21, 17 + h),
                (20, 22 + h),
                (18, 26 + h),
                (14, 29 + h),
                (9, 31 + h),
                (4, 32 + h),
            ],
            None,
        )
    x, y, z = BALANCE
    box(base, "case", (x, y + 27, 836.5), (159, 335, 28), None)
    slab(frame[0], "edge", (x, y + 27, 826.5), (158, 334, 8), 18, INK)
    slab(frame[0], "case", (x, y + 27, 839), (159, 335, 23), 18, WHITE, 3)
    block(frame, "sensor", (x, y, 853.5), (70, 70, 6), INK)
    pan = (
        xform(visual, "/World/Objects/pan", BALANCE),
        slide(sim, "pan", BALANCE, 0.09, "Z", (-19, 0), 120.0, 8.5),
    )
    box(pan[1], "top", (0, 0, -3), (155, 273, 6), None)
    slab(pan[0], "top", (0, 0, -3), (155, 273, 6), 17, (0.42, 0.51, 0.57))
    slab(pan[0], "inset", (0, 0, -0.42), (150, 268, 1), 15, (0.16, 0.225, 0.27), 0.35)
    display(visual)
    screen = visual.GetPrimAtPath("/World/Display")
    screen.GetAttribute("xformOp:translate").Set(mm((x, y + 165, 851.5)))
    screen.GetAttribute("xformOp:rotateX").Set(0.0)
    UsdGeom.Xformable(screen).AddScaleOp().Set(Gf.Vec3f(0.54))
    for sign, side in ((-1, "a"), (1, "b")):
        button = xform(visual, "/World/Frame/key_" + side, (x + sign * 67, y + 165, 850.4))
        hull(button, "key", [(9, 0), (9, 1), (8, 1.7)], JADE if sign > 0 else STEEL)
        box(button, "minus", (0, 0, 1.75), (9, 1.4, 0.15), WHITE)
        if sign > 0:
            box(button, "plus", (0, 0, 1.75), (1.4, 9, 0.15), WHITE)
    visual.GetRootLayer().Export(str(MODELS / "bun_weighing.usdc"))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [Sdf.Reference("./stack_blocks_physics.usdc", "/Table")]
    out.Export(str(MODELS / "bun_weighing_physics.usdc"))


if __name__ == "__main__":
    main()
