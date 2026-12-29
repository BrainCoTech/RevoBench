"""Build a rear-hinged desktop stapler and one collated refill. Dimensions in mm."""

from itertools import pairwise

import numpy as np
import trimesh
from build_common import MODELS, layer, mm, physx, xform
from build_proposal_27_reindex_tubes import hull
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

BASE, MAG, COVER = "E_body_2", "E_stapler_needle_3", "E_shell_1"
STRIP = "staple_strip"
ORIGIN = (4.15, 598.2, 822.65)
REFILL = (42, 493, 822.65)
PIVOT = (-61, 0, 35)
ZERO = (0, 0, 0)

# Linear RGB, metallic, roughness, static and dynamic friction.
FINISH = {
    "rubber": ((0.016, 0.020, 0.028), 0.0, 0.78, 0.95, 0.85),
    "graphite": ((0.038, 0.050, 0.068), 0.48, 0.34, 0.55, 0.45),
    "ink": ((0.013, 0.024, 0.047), 0.06, 0.42, 0.65, 0.55),
    "navy": ((0.022, 0.071, 0.155), 0.13, 0.34, 0.68, 0.55),
    "grip": ((0.022, 0.043, 0.078), 0.0, 0.62, 0.90, 0.80),
    "vermilion": ((0.82, 0.104, 0.032), 0.2, 0.32, 0.60, 0.50),
    "steel": ((0.48, 0.54, 0.61), 0.92, 0.32, 0.33, 0.26),
    "satin": ((0.25, 0.30, 0.36), 0.88, 0.38, 0.33, 0.26),
    "nickel": ((0.68, 0.71, 0.74), 0.96, 0.20, 0.33, 0.26),
    "zinc": ((0.69, 0.72, 0.75), 0.89, 0.31, 0.50, 0.42),
}


def rim(x0, x1, width, z, radius, steps=4):
    """Rounded rectangle sampled on a horizontal section."""
    for end, side in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        for angle in np.linspace(0, np.pi / 2, steps + 1):
            x = (x1 if end > 0 else x0) + end * radius * (np.cos(angle) - 1)
            y = side * (width / 2 + radius * (np.sin(angle) - 1))
            yield x, y, z


def loft(*sections):
    return np.array([p for section in sections for p in rim(*section)])


def plate(x0, x1, width, low, high, radius, bevel, y=0):
    return loft(
        (x0 + bevel, x1 - bevel, width - 2 * bevel, low, radius - bevel),
        (x0, x1, width, low + bevel, radius),
        (x0, x1, width, high - bevel, radius),
        (x0 + bevel, x1 - bevel, width - 2 * bevel, high, radius - bevel),
    ) + [0, y, 0]


def rod(a, b, radius, n=24):
    direction = np.subtract(b, a)
    local = np.cross(direction, [0, 0, 1])
    local = local / np.linalg.norm(local)
    cross = np.cross(direction / np.linalg.norm(direction), local)
    t = np.arange(n)[:, None] * (2 * np.pi / n)
    ring = radius * (np.cos(t) * local + np.sin(t) * cross)
    return np.vstack((ring + a, ring + b))


def bed():
    yield "sole", "rubber", plate(-75.5, 75.5, 37, 0, 2.6, 10, 0.55)
    yield "reveal", "satin", plate(-76, 76, 38, 2.6, 3.65, 10, 0.25)
    yield (
        "casting",
        "graphite",
        loft(
            (-76, 76, 38, 3.65, 10),
            (-77, 77, 39, 4.6, 11),
            (-76.7, 76.7, 38.5, 8.1, 11),
            (-75.6, 75.6, 36.6, 9.7, 10),
            (-74, 74, 34, 10.3, 9),
        ),
    )
    yield "anvil", "steel", plate(50, 72, 27, 10.3, 11.9, 5.2, 0.55)
    yield "anvil_button", "nickel", plate(53, 57, 4, 11.9, 12.45, 1.95, 0.15)
    yield (
        "heel",
        "ink",
        loft(
            (-74, -21, 34, 10.3, 6),
            (-73, -22, 34, 12.5, 6),
            (-72, -29, 33.5, 17.5, 5),
            (-71, -30, 32, 18.5, 4),
        ),
    )
    yield "saddle", "satin", plate(-48, -32, 17.4, 18.5, 20, 1.6, 0.25)
    # Two stamped cheeks flank the rotating barrel, with coaxial rivet heads.
    top = [(-61 + 8 * np.cos(t), 35 + 8 * np.sin(t)) for t in np.linspace(0, np.pi, 17)]
    for s, side in ((-1, "near"), (1, "far")):
        yield "clinch_" + side, "satin", plate(61.2, 64, 7, 11.9, 12.35, 1.35, 0.15, s * 5)
        cheek = [(-69, 18.5), (-38, 18.5), (-41, 23), *top]
        yield (
            "cheek_" + side,
            "graphite",
            np.array([(x, s * y, z) for x, z in cheek for y in (11.4, 16)]),
        )
        for name, y0, y1, r, mat in (
            ("bushing", 11.05, 11.4, 5, "satin"),
            ("washer", 16, 16.7, 5.8, "ink"),
            ("rivet", 16.7, 17.6, 4.6, "steel"),
            ("head", 17.6, 17.95, 3.3, "nickel"),
        ):
            yield name + "_" + side, mat, rod((-61, s * y0, 35), (-61, s * y1, 35), r)


def spring():
    # Successive turns share wire sections normal to the helix tangent.
    for t in np.linspace(0, 18 * np.pi, 9 * 12 + 1):
        pitch = 33.6 / (18 * np.pi)
        radial = np.array([0, np.cos(t), np.sin(t)])
        tangent = [pitch, -2.8 * np.sin(t), 2.8 * np.cos(t)]
        cross = np.cross(tangent, radial) / np.linalg.norm(tangent)
        center = [-43.6 + pitch * t, 0, 26] + 2.8 * radial
        angle = np.arange(8)[:, None] * (np.pi / 4)
        yield center + 0.43 * (np.cos(angle) * radial + np.sin(angle) * cross)


def magazine():
    yield "floor", "steel", plate(-48, 66, 17.4, 20, 21.8, 1.15, 0.22)
    # The open bay runs from the follower at -1.6 to the stop at +64.
    # The 8.2 mm central guide fits between the two legs of the refill.
    yield "guide", "satin", plate(-1.6, 64, 8.2, 21.8, 25.2, 0.8, 0.35)
    yield "front_stop", "nickel", plate(64, 66, 14, 21.8, 30.35, 0.42, 0.18)
    yield "back_stop", "satin", plate(-48, -44, 14, 21.8, 30.35, 0.6, 0.2)
    for s, name in ((-1, "near"), (1, "far")):
        # The window through each wall shows the wire legs even with the lid shut.
        for part, x0, x1, z0, z1 in (
            ("lower", -48, 66, 21.8, 24.6),
            ("upper", -48, 66, 27.6, 30.35),
            ("rear", -48, 28, 24.6, 27.6),
            ("front", 50, 66, 24.6, 27.6),
        ):
            yield f"wall_{name}_{part}", "steel", plate(x0, x1, 1.6, z0, z1, 0.52, 0.12, s * 7.8)
        yield "lip_" + name, "nickel", plate(-47, 65, 0.85, 28.95, 30.1, 0.36, 0.17, s * 9.025)
        yield "nose_" + name, "satin", plate(55, 65.6, 1.2, 20.3, 28.95, 0.5, 0.2, s * 9.2)
    # Parked for loading. The spring and follower are part of the magazine,
    # with no feeding force, constraint or attachment on the loose staples.
    yield "follower", "nickel", plate(-9.6, -1.6, 13.5, 21.8, 29.1, 1.1, 0.4)
    yield "release", "vermilion", plate(-8.7, -2.5, 11, 29.1, 30.6, 1.5, 0.4)
    for i in range(3):
        x = -7.4 + 1.8 * i
        yield f"knurl_{i}", "vermilion", plate(x - 0.38, x + 0.38, 8, 30.6, 31.1, 0.35, 0.16)
    yield "spring_rod", "satin", rod((-44, 0, 26), (-9.6, 0, 26), 0.95)
    for i, (a, b) in enumerate(pairwise(spring())):
        yield f"spring_{i:03}", "nickel", np.vstack((a, b))


def cover():
    yield "barrel", "ink", rod((-61, -11, 35), (-61, 11, 35), 6.7, 32)
    yield "neck", "ink", plate(-61, -43, 21.8, 33.5, 41.3, 3, 0.75)
    yield (
        "apron",
        "ink",
        loft(
            (-47, 73, 26, 32.8, 7),
            (-48, 75, 29.5, 33.5, 8),
            (-49, 76, 31, 35, 9),
        ),
    )
    yield "driver", "steel", plate(-41, 69, 18, 32.05, 32.8, 3, 0.24)
    yield "pressure_leaf", "satin", plate(-0.8, 63.8, 11.8, 30.65, 32.05, 2, 0.34)
    yield "hammer", "nickel", plate(64.3, 66.3, 14, 30.95, 32.05, 0.5, 0.2)
    for x in (-35, -16, 6, 56):
        z = 32.05 if x < 0 else 30.65
        yield f"stud_{x + 35}", "nickel", plate(x - 1.8, x + 1.8, 3.6, z - 0.42, z, 1.79, 0.13)
    yield (
        "shell",
        "navy",
        loft(
            (-49, 76, 31, 35, 9),
            (-49.5, 76.6, 32.5, 36.2, 9),
            (-49, 76.5, 34, 40, 10),
            (-46, 75.5, 34.8, 44, 11),
            (-34, 73.5, 34, 47.8, 12),
            (-20, 70.5, 31, 50.5, 12),
            (-12, 67, 28, 52, 11),
        ),
    )
    yield (
        "palm",
        "grip",
        loft(
            (-11.5, 66.5, 27.5, 52, 11),
            (-11, 66, 27.3, 52.7, 11),
            (-8, 64, 25, 54, 10),
            (1, 57, 21, 55.2, 9),
            (15, 47, 13, 56, 6),
            (24, 37, 5, 56.2, 2.4),
        ),
    )


def refill():
    # Three convex pieces meet flush at each bend. Bevel the edges between
    # adjacent wires and grind the tips, keeping the U open underneath.
    crown, leg = [], []
    for x, d in ((0, 0.075), (0.075, 0), (0.925, 0), (1, 0.075)):
        for s in (-1, 1):
            crown.append((x, s * (6.4 - d), 6.25))
            for t in np.linspace(0, np.pi / 2, 6):
                y = 5.3 + (1.1 - d) * np.cos(t)
                crown.append((x, s * y, 6.5 + (1.1 - d) * np.sin(t)))
        leg.extend(
            (x, y, z)
            for y, z in (
                (5.05 + d, 6.25),
                (6.4 - d, 6.25),
                (6.4 - d, 0.35),
                (6.05 - d, d),
                (5.4 + d, d),
                (5.05 + d, 0.35),
            )
        )
    for i in range(60):
        shift = np.array([i - 30, 0, 0])
        yield f"crown_{i:02}", "zinc", crown + shift
        for s, name in ((-1, "near"), (1, "far")):
            yield f"{name}_{i:02}", "zinc", leg * np.array([1, s, 1]) + shift


def finish(view, sim, name, spec):
    rgb, metal, roughness, static, dynamic = spec
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(view, path)
    shader = UsdShade.Shader.Define(view, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    surface = UsdShade.Material.Define(sim, "/Surfaces/" + name)
    api = UsdPhysics.MaterialAPI.Apply(surface.GetPrim())
    api.CreateStaticFrictionAttr(static)
    api.CreateDynamicFrictionAttr(dynamic)
    api.CreateRestitutionAttr(0)
    return mat, surface


def shape(parent, name, solid):
    mesh = UsdGeom.Mesh.Define(parent.GetStage(), parent.GetPath().AppendChild(name))
    # Cook in millimetres to resolve the wire bevels, then map to stage metres.
    mesh.AddScaleOp().Set(Gf.Vec3f(0.001))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((solid.vertices * 1000).astype("f")))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(solid.faces), 3))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(solid.faces.ravel().astype("i")))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy((solid.bounds * 1000).astype("f")))
    return mesh


def body(display, rigid, parts, mass, materials, origin=ZERO):
    solids = []
    for name, finish_name, points in parts:
        mat, surface = materials[finish_name]
        vertices = np.unique(np.round(points - np.array(origin), 7), axis=0)
        solid = trimesh.Trimesh(vertices * 0.001, hull(vertices), process=False)
        solid.remove_unreferenced_vertices()
        solids.append(solid)
        visual = shape(display, name, solid)
        visual.CreateDisplayColorAttr([FINISH[finish_name][0]])
        # Split normals on flat sheet faces and machined ends. Keep the rolled
        # edges and the moulded parts smooth without rounding off the windows.
        normals = solid.vertex_normals[solid.faces]
        if finish_name not in {"navy", "grip"}:
            flat = np.max(abs(solid.face_normals), axis=1) > 0.999999
            normals[flat] = solid.face_normals[flat, None]
        visual.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3).astype("f")))
        visual.SetNormalsInterpolation("faceVarying")
        UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(mat)
        prim = shape(rigid, name, solid).GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        physx(prim, "Collision", "contactOffset", 0.00025)
        physx(prim, "Collision", "restOffset", 0.0)
        # Preserve sub-millimetre wire and sheet thicknesses during cooking.
        physx(prim, "ConvexHullCollision", "minThickness", 0.0)
        prim.CreateAttribute(
            "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, custom=False
        ).Set(255)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(surface, materialPurpose="physics")

    api = UsdPhysics.RigidBodyAPI.Apply(rigid)
    api.CreateRigidBodyEnabledAttr(True)
    api.CreateKinematicEnabledAttr(False)
    physx(rigid, "RigidBody", "sleepThreshold", 0.0)
    rigid.CreateAttribute(
        "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, custom=False
    ).Set(False)
    physx(rigid, "ContactReport", "threshold", 0.0)
    # Integrate each link in SI units, then scale its inertia to the design mass.
    props = trimesh.util.concatenate(solids).mass_properties
    values, axes = np.linalg.eigh(props.inertia * (mass / props.mass))
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    m = UsdPhysics.MassAPI.Apply(rigid)
    m.CreateMassAttr(mass)
    m.CreateCenterOfMassAttr(Gf.Vec3f(*props.center_mass))
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
    m.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))


def joints(sim):
    # Floating articulation. The magazine is bolted to the bed, never to the desk.
    base = sim.GetPrimAtPath("/stapler/" + BASE)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    physx(base, "Articulation", "sleepThreshold", 0.0)
    base.CreateAttribute(
        "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, custom=False
    ).Set(True)
    mount = UsdPhysics.FixedJoint.Define(sim, "/stapler/magazine_mount")
    mount.CreateBody0Rel().SetTargets([base.GetPath()])
    mount.CreateBody1Rel().SetTargets(["/stapler/" + MAG])
    hinge = UsdPhysics.RevoluteJoint.Define(sim, "/stapler/RevoluteJoint_stapler_1_up")
    hinge.CreateBody0Rel().SetTargets([base.GetPath()])
    hinge.CreateBody1Rel().SetTargets(["/stapler/" + COVER])
    hinge.CreateLocalPos0Attr(Gf.Vec3f(mm(PIVOT)))
    hinge.CreateLocalPos1Attr(Gf.Vec3f(0))
    hinge.CreateAxisAttr("Y")
    hinge.CreateLowerLimitAttr(-116)
    hinge.CreateUpperLimitAttr(0)
    physx(hinge.GetPrim(), "Joint", "jointFriction", 0.015)
    drive = UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(0)
    drive.CreateDampingAttr(0.000235)
    drive.CreateTargetPositionAttr(0)
    drive.CreateTargetVelocityAttr(0)


def main():
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    materials = {key: finish(view, sim, key, spec) for key, spec in FINISH.items()}
    station = "/World/Objects/stapler"
    xform(view, station, ORIGIN)
    xform(sim, "/stapler", ORIGIN)
    UsdGeom.Xform.Define(view, station + "/Model")
    for name, frame, parts, mass in (
        (BASE, ZERO, bed, 0.150),
        (MAG, ZERO, magazine, 0.028),
        (COVER, PIVOT, cover, 0.061),
    ):
        link = UsdGeom.Xform.Define(view, station + "/Model/" + name)
        link.AddTransformOp().Set(Gf.Matrix4d(1).SetTranslate(mm(frame)))
        rigid = xform(sim, "/stapler/" + name, frame)
        body(link.GetPrim(), rigid, parts(), mass, materials, frame)
    joints(sim)
    # The refill has a world frame independent of the moving stapler.
    strip = xform(view, "/World/" + STRIP, REFILL)
    free = xform(sim, "/" + STRIP, REFILL)
    for obj in (strip, free):
        UsdGeom.Xformable(obj).AddOrientOp().Set(Gf.Quatf(1))
    body(strip, free, refill(), 0.0158, materials)
    view.GetRootLayer().Export(str(MODELS / "open_stapler.usdc"))

    table = sim.DefinePrim("/Table")
    table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
    physx(table, "ContactReport", "threshold", 0.0)
    for p in table.GetChildren():
        if p.HasAPI(UsdPhysics.CollisionAPI):
            physx(p, "Collision", "contactOffset", 0.00025)
            physx(p, "Collision", "restOffset", 0.0)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    out.GetPrimAtPath("/Table").referenceList.explicitItems = [
        Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
    ]
    out.Export(str(MODELS / "open_stapler_physics.usdc"))


if __name__ == "__main__":
    main()
