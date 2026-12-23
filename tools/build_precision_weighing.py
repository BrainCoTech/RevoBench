"""Build matching display and contact geometry for the two sliding measuring scoops.

Run with usd-core 24.5. Dimensions below are in mm. All beads are present at
reset. A scoop carries the bottom row off the edge of its shelf. Its trailing
plate supports the rest of the magazine until the spring returns the scoop.
"""

from math import cos, pi, sin
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

MODELS = Path(__file__).resolve().parents[1] / "src/revobench/models"
INK = (0.025, 0.049, 0.076)
STEEL = (0.22, 0.31, 0.39)
WHITE = (0.77, 0.83, 0.85)
GOLD = (1.0, 0.34, 0.035)
AQUA = (0.015, 0.58, 0.55)
LIGHT = (0.17, 1.0, 0.72)
RADIUS = 6.5
PITCH = 16
FLOOR = 953
Y = 565


def mm(values):
    return Gf.Vec3d(*values) * 0.001


def physx(prim, api, prop, value):
    prim.AddAppliedSchema(f"Physx{api}API")
    key = "physx" + api + ":" + prop
    prim.CreateAttribute(key, Sdf.ValueTypeNames.Float, custom=False).Set(value)


def layer():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    return stage


def xform(stage, path, xyz):
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp().Set(mm(xyz))
    return root.GetPrim()


def rigid(prim, mass):
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
    physx(prim, "RigidBody", "sleepThreshold", 0.0)


def collision(prim):
    UsdPhysics.CollisionAPI.Apply(prim)
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)
    material = UsdShade.Material.Get(prim.GetStage(), "/Guide")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def box(root, name, center, size, color):
    part = UsdGeom.Cube.Define(root.GetStage(), root.GetPath().AppendChild(name))
    part.CreateSizeAttr(1.0)
    part.AddTranslateOp().Set(mm(center))
    part.AddScaleOp().Set(Gf.Vec3f(mm(size)))
    if color:
        part.CreateDisplayColorAttr([color])
    else:
        collision(part.GetPrim())
    return part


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
    # Screen slopes up towards the robot. The camera looks from +Y along -Y.
    screen = xform(stage, "/World/Display", (0, 701, 848))
    UsdGeom.Xformable(screen).AddRotateXOp().Set(-22.0)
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


def main():
    visual, sim = layer(), layer()
    visual.SetDefaultPrim(UsdGeom.Xform.Define(visual, "/World").GetPrim())
    frame = xform(visual, "/World/Frame", (0, 0, 0))
    UsdGeom.Xform.Define(visual, "/World/Objects")
    root = UsdGeom.Xform.Define(sim, "/Balance").GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    physx(root, "Articulation", "sleepThreshold", 0.0)
    base = xform(sim, "/Balance/base", (0, 0, 0))
    rigid(base, 4.0)
    UsdPhysics.FixedJoint.Define(sim, "/Balance/mount").CreateBody1Rel().SetTargets(
        [base.GetPath()]
    )
    material = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    material.CreateStaticFrictionAttr(0.08)
    material.CreateDynamicFrictionAttr(0.05)
    material.CreateRestitutionAttr(0.0)

    def solid(pair, name, center, size, color):
        box(pair[0], name, center, size, color)
        box(pair[1], name, center, size, None)

    def part(name, xyz, *params):
        return (xform(visual, "/World/Objects/" + name, xyz), slide(sim, name, xyz, *params))

    stand = frame, base
    solid(stand, "foot", (0, Y, 834), (244, 206, 23), INK)
    solid(stand, "load_cell", (0, Y, 852), (95, 94, 16), STEEL)
    pan = part("pan", (0, Y, 886), 0.09, "Z", (-22, 0), 120.0, 8.5)
    solid(pan, "plate", (0, 0, -3), (224, 180, 6), WHITE)
    for sign, label in ((-1, "a"), (1, "b")):
        solid(pan, "end_" + label, (sign * 110, 0, 19), (4, 180, 38), WHITE)
        solid(pan, "rim_" + label, (0, sign * 88, 19), (216, 4, 38), WHITE)
    display(visual)

    positions, colors = [], []
    for sign, name, count, tint in ((-1, "bulk", 8, GOLD), (1, "fine", 1, AQUA)):
        x = sign * 132
        span = PITCH * count
        solid(stand, name + "_post", (sign * 195, Y, 884.75), (40, 158, 124.5), STEEL)
        solid(stand, name + "_shelf", (sign * 161, Y, FLOOR - 3), (138, 164, 6), INK)
        # Guides are clear between the steel uprights and the top retaining bar.
        box(frame, name + "_upright", (sign * 159, Y, FLOOR + 100), (10, span + 5, 171), STEEL)
        box(frame, name + "_top", (sign * 151, Y, FLOOR + 189), (35, span + 7, 5), INK)
        box(frame, name + "_support", (sign * 218, Y, FLOOR + 11), (10, 150, 23), INK)
        box(frame, name + "_bridge", (sign * 188, Y, FLOOR + 25), (63, span + 4, 7), STEEL)
        # Each vertical lane feeds exactly one sphere into the empty pocket.
        for k in range(count + 1):
            y = Y + k * PITCH - span / 2
            box(base, f"{name}_rib{k}", (x, y, FLOOR + 100), (16, 1.4, 171), None)
            for n in (-1, 1):
                box(
                    frame,
                    f"{name}_rib{k}_{n + 1}",
                    (x + n * 7.5, y, FLOOR + 100),
                    (2, 1.4, 171),
                    STEEL,
                )
        for n in (-1, 1):
            side = name + ("_inner" if n == -1 else "_outer")
            box(base, side, (x + sign * n * 8.3, Y, FLOOR + 100), (1.8, span + 2, 171), None)
            for h in (18, 100, 181):
                box(
                    frame,
                    side + str(h),
                    (x + sign * n * 8.3, Y, FLOOR + h),
                    (1.8, span + 2, 5),
                    STEEL,
                )
        solid(stand, name + "_cap", (x, Y, FLOOR + 187.5), (21, span + 6, 4), tint)
        # Alternating bead colors make motion down the lanes visible.
        for k in range(count):
            y = Y + (k - (count - 1) / 2) * PITCH
            for level in range(13):
                pos = (x, y, FLOOR + RADIUS + 0.035 + level * (2 * RADIUS + 0.03))
                ball = UsdGeom.Sphere.Define(sim, f"/bead_{len(positions):03}")
                ball.CreateRadiusAttr(RADIUS / 1000)
                ball.AddTranslateOp().Set(mm(pos))
                rigid(ball.GetPrim(), 0.001)
                collision(ball.GetPrim())
                positions.append(mm(pos))
                colors.append((0 if sign < 0 else 2) + level % 2)
        limits = (0, 60) if sign < 0 else (-60, 0)
        scoop = part(name, (x, Y, FLOOR), 0.070, "X", limits, 21.0, 1.8)
        solid(scoop, "back", (sign * 42, 0, 6.8), (69, span + 4, 13.1), tint)
        solid(scoop, "lip", (-sign * 9, 0, 6.8), (3, span + 4, 13.1), tint)
        for k in range(count + 1):
            solid(scoop, f"slot{k}", (0, k * PITCH - span / 2, 6.8), (15, 1.4, 13.1), tint)
        solid(scoop, "shaft", (sign * 56, -95, 6.8), (21, 188, 12), tint)
        solid(scoop, "grip", (sign * 56, -180, 19), (12, 46, 38), tint)
        box(scoop[0], "pad", (sign * 56, -180, 38), (12, 45, 1), INK)

    beads = UsdGeom.PointInstancer.Define(visual, "/World/Beads")
    for i, tint in enumerate((GOLD, (1.0, 0.64, 0.09), AQUA, (0.04, 0.84, 0.9))):
        ball = UsdGeom.Sphere.Define(visual, f"/World/Beads/color{i}")
        ball.CreateRadiusAttr(RADIUS / 1000)
        ball.CreateDisplayColorAttr([tint])
        beads.CreatePrototypesRel().AddTarget(ball.GetPath())
    beads.CreateProtoIndicesAttr(colors)
    beads.CreatePositionsAttr(positions)
    beads.CreateExtentAttr([(-0.6, 0.15, 0.8), (0.6, 0.98, 1.3)])
    visual.GetRootLayer().Export(str(MODELS / "precision_weighing.usdc"))
    # Author the relative table reference on the outgoing layer, not the
    # anonymous build stage (which has no asset resolution directory).
    layer_out = Sdf.Layer.CreateAnonymous()
    layer_out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(layer_out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [Sdf.Reference("./stack_blocks_physics.usdc", "/Table")]
    layer_out.Export(str(MODELS / "precision_weighing_physics.usdc"))


if __name__ == "__main__":
    main()
