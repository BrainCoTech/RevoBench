"""Generate the kitchen scale, steamed buns and spring tongs in millimetres (usd-core 24.5)."""

from math import atan2, cos, degrees, hypot, pi, sin

from build_common import MODELS, box, collision, layer, mm, rigid, xform
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

INK = (0.025, 0.049, 0.076)
STEEL = (0.22, 0.31, 0.39)
WHITE = (0.77, 0.83, 0.85)
LIGHT = (0.17, 1.0, 0.72)
JADE = (0.044, 0.225, 0.205)
BRASS = (0.62, 0.303, 0.115)
PAD = (0.024, 0.041, 0.047)
GRIP = (0.029, 0.095, 0.102)
CHROME = (0.54, 0.595, 0.61)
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


def finish(root, color):
    """Satin stainless steel, a copper accent and moulded silicone."""
    stage = root.GetStage()
    kind = "Steel" if color == CHROME else "Copper" if color == BRASS else "Silicone"
    path = "/World/Looks/" + kind
    material = UsdShade.Material.Get(stage, path)
    if not material:
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
            0.58 if kind == "Silicone" else 0.29
        )
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(
            0.0 if kind == "Silicone" else 0.83
        )
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(root).Bind(material)


def mould(pair, name, center, size, radius, color, angle=0):
    """Use the very same bevel loops for the display and physical solids."""
    for root, tint in zip(pair, (color, None)):
        part = xform(root.GetStage(), str(root.GetPath()) + "/" + name, center)
        if angle:
            UsdGeom.Xformable(part).AddRotateYOp().Set(angle)
        slab(part, "solid", (0, 0, 0), size, radius, tint, min(radius * 0.57, 1.5))
        if tint in (CHROME, BRASS, GRIP):
            finish(part, tint)


def turned(pair, name, rings, color, offset=(0, 0, 0), transverse=False):
    for root, tint in zip(pair, (color, None)):
        part = xform(root.GetStage(), str(root.GetPath()) + "/" + name, offset)
        if transverse:
            UsdGeom.Xformable(part).AddRotateXOp().Set(90)
        hull(part, "solid", rings, tint, 48)
        if tint in (CHROME, BRASS, GRIP):
            finish(part, tint)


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
    # The thumb slider travels outside the barrel. The opposite side supports
    # four fingers, with the entire loaded span clear of the two ferrules.
    barrel = (0, 5, 0)
    turned(
        handle, "grip", [(15, 9), (17, 11), (18, 15), (18, 126), (17, 131), (15, 133)], GRIP, barrel
    )
    turned(handle, "collar", [(26, 0), (28, 1.5), (28, 4), (26, 6), (17, 11)], CHROME)
    turned(handle, "ferrule", [(16.7, 9), (17.6, 10), (17.6, 12)], BRASS, barrel)
    turned(handle, "guard", [(17, 130), (17.5, 132), (17, 135), (15, 137)], CHROME, barrel)
    turned(handle, "neck", [(9, -13), (11, -9), (11, 0)], CHROME)
    for sign, side in ((-1, "back"), (1, "front")):
        mould(handle, side, (0, sign * 11, -23), (12, 4, 34), 2, CHROME)
    turned(handle, "axle", [(5.5, -15), (6.5, -14), (6.5, 14), (5.5, 15)], BRASS, (0, 0, -36), True)
    turned(handle, "bolt", [(3, -15.6), (3, 15.6)], CHROME, (0, 0, -36), True)
    press = object_pair(view, sim, "thumb_press", "/Tongs/press", ORIGIN, 0.027)
    turned(press, "button", [(12, 148), (14, 149), (14, 153), (13, 155), (10, 156)], CHROME)
    turned(press, "stem", [(5, 133), (5, 149)], CHROME)
    mould(press, "bridge", (0, -11, 150.5), (12, 18, 5), 4, CHROME)
    mould(press, "slide", (0, -17.5, 113), (10, 5, 78), 2.5, CHROME)
    mould(press, "thumb_pad", (0, -19.5, 73), (25, 7, 43), 3.5, GRIP)
    mould(press, "rod", (0, 0, -11), (7, 7, 21), 3.5, CHROME)
    mould(press, "yoke", (0, 0, -17), (66, 12, 5), 5, CHROME)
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
        mould(press, side, (sign * 27, 0, -25.5), (12, 12, 12), 5, GRIP)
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
        mould(jaw, "crank", (sign * 16.5, 0, 0), (25, 11, 5), 4, CHROME)
        for root, paint in zip(jaw, (BRASS, None)):
            ball = UsdGeom.Sphere.Define(root.GetStage(), root.GetPath().AppendChild("follower"))
            ball.AddTranslateOp().Set(mm((sign * 27, 0, 0)))
            ball.CreateRadiusAttr(0.004)
            if paint:
                ball.CreateDisplayColorAttr([paint])
            else:
                collision(ball.GetPrim())
        mould(
            jaw,
            "beam",
            (sign * 23.5, 0, -36),
            (7, 12, hypot(33, 72)),
            3.5,
            CHROME,
            -sign * degrees(atan2(33, 72)),
        )
        mould(
            jaw,
            "blade",
            (sign * 41.5, 0, -82.5),
            (5, 25, hypot(3, 25)),
            2.5,
            CHROME,
            -sign * degrees(atan2(3, 25)),
        )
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


def slide(stage, name, origin, mass, axis, limits, spring, damping):
    body = xform(stage, "/Balance/" + name, origin)
    rigid(body, mass)
    joint = UsdPhysics.PrismaticJoint.Define(stage, str(body.GetPath()) + "_slide")
    joint.CreateBody0Rel().SetTargets(["/Balance/base"])
    joint.CreateBody1Rel().SetTargets([body.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(mm(origin)))
    joint.CreateAxisAttr(axis)
    joint.CreateLowerLimitAttr(limits[0] * 0.001)
    joint.CreateUpperLimitAttr(limits[1] * 0.001)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(spring)
    drive.CreateDampingAttr(damping)
    drive.CreateTargetPositionAttr(0.0)
    return body


def display(stage):
    x, y, _ = BALANCE
    screen = xform(stage, "/World/Display", (x, y + 165, 851.5))
    UsdGeom.Xformable(screen).AddRotateXOp().Set(0.0)
    box(screen, "case", (0, 0, -6), (206, 68, 12), STEEL)
    box(screen, "glass", (0, 0, 0), (199, 61, 2), INK)
    for i, x in enumerate((51, 13, -25)):
        for j, (u, v) in enumerate(
            ((0, -21), (-13, -11), (-13, 11), (0, 21), (13, 11), (13, -11), (0, 0))
        ):
            seg = box(
                screen, f"d{i}_{j}", (x + u, v, 1.5), (23, 3.8, 1) if not u else (3.8, 18, 1), LIGHT
            )
            if i != 2 or j == 6:
                seg.CreateVisibilityAttr("invisible")
    # Round lowercase g, distinct from the segmented 9.
    box(screen, "stem", (-71, 1, 1.5), (2.6, 17, 1), WHITE)
    for name, y, arc in (("bowl", 0, 2 * pi), ("tail", 9, 2.55)):
        mesh = UsdGeom.Mesh.Define(stage, "/World/Display/" + name)
        points = [
            mm((-65 - r * cos(a), y + r * sin(a), 2))
            for a in (i * arc / 32 for i in range(33))
            for r in (4.7, 7.3)
        ]
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4] * 32)
        mesh.CreateFaceVertexIndicesAttr([2 * i + j for i in range(32) for j in (0, 2, 3, 1)])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDisplayColorAttr([WHITE])
    UsdGeom.Xformable(screen).AddScaleOp().Set(Gf.Vec3f(0.54))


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
        for dx, suffix in ((-10, "_l"), (10, "_r")):
            turned(
                frame, side + suffix, [(3.8, 0), (3.8, 134)], CHROME, (x + dx, y + sign * 31, 834.5)
            )
        mould(frame, side + "_rest", (x, y + sign * 31, 969.5), (35, 18, 8), 6, GRIP)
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
