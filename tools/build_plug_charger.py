"""Build the corded wall adapter and surface-mounted double outlet.

Coordinates are millimetres. +X is the insertion axis. Both origins are on
the mating faces, halfway between the blades. Each piece is a closed convex
solid shared by the renderer, tactile ray caster and PhysX.
"""

from itertools import product
from pathlib import Path

import numpy as np
import trimesh
from build_common import layer, mm, physx
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

MODELS = Path(__file__).resolve().parents[1] / "src/revobench/models"
START = (-130, 460, 845.7)
SOCKET = (28, 541, 917.5)
PITCH = 12.70
BLADE = (17.0, 1.55, 6.35)
SLOT = (21.0, 2.65, 6.99)

# Linear albedo, roughness, metalness, static and dynamic friction.
FINISH = {
    "Porcelain": ((0.79, 0.80, 0.78), 0.42, 0, 0.85, 0.75),
    "Grip": ((0.47, 0.51, 0.52), 0.58, 0, 0.85, 0.75),
    "Graphite": ((0.039, 0.050, 0.065), 0.48, 0, 0.60, 0.48),
    "Rubber": ((0.016, 0.020, 0.024), 0.64, 0, 0.80, 0.70),
    "Nickel": ((0.62, 0.56, 0.46), 0.29, 0.88, 0.25, 0.20),
    "Panel": ((0.57, 0.62, 0.66), 0.57, 0, 0.48, 0.36),
    "Insert": ((0.86, 0.85, 0.81), 0.50, 0, 0.35, 0.25),
    "Teal": ((0.01, 0.40, 0.43), 0.35, 0, 0.50, 0.40),
    "Alloy": ((0.23, 0.30, 0.35), 0.30, 0.73, 0.35, 0.28),
}


def box(center, size):
    return trimesh.creation.box(size).apply_translation(center)


def molded(start, end, width, height, radius, bevel=0, y=0, z=0):
    """Rounded YZ cross section with a smaller perimeter at each end."""
    sections = [(start + bevel, 0), (end - bevel, 0)]
    if bevel:
        sections.extend([(start, bevel), (end, bevel)])
    arc = np.linspace(0, np.pi / 2, 6)
    points = []
    for x, cut in sections:
        for sy, sz in product((-1, 1), repeat=2):
            for a in arc:
                dy = width / 2 - radius + (radius - cut) * np.cos(a)
                dz = height / 2 - radius + (radius - cut) * np.sin(a)
                points.append((x, y + sy * dy, z + sz * dz))
    return trimesh.convex.convex_hull(np.array(points))


def round_part(start, end, r1, r2, y=0, z=0):
    angles = np.arange(24) * np.pi / 12
    return trimesh.convex.convex_hull(
        np.array(
            [
                (x, y + r * np.cos(a), z + r * np.sin(a))
                for x, r in ((start, r1), (end, r2))
                for a in angles
            ]
        )
    )


def adapter():
    yield "housing", "Porcelain", molded(-63, -6, 44, 46, 7, 1)
    yield "seam", "Graphite", molded(-6, -5.4, 42, 44, 6)
    yield "nose", "Porcelain", molded(-5.4, 0, 44, 46, 7, 1.2)
    yield "band", "Alloy", molded(-64, -63, 42, 44, 6)
    yield "cap", "Graphite", molded(-68, -64, 43, 45, 6.5, 1)
    for side, sign in (("left", -1), ("right", 1)):
        for i in range(4):
            yield (
                f"rib_{side}_{i}",
                "Grip",
                molded(-60 + 2.4 * i, -59 + 2.4 * i, 0.56, 23 - 2 * i, 0.28, 0.16, sign * 22.28),
            )
        length, thickness, height = BLADE
        # A stamped, clipped tip. The long sides have constant section.
        points = [
            (x, sign * PITCH / 2 + sy * thickness / 2, sz * (height / 2 - cut))
            for sy, sz in product((-1, 1), repeat=2)
            for x, cut in ((0, 0), (length - 0.7, 0), (length, 0.7))
        ]
        yield "blade_" + side, "Nickel", trimesh.convex.convex_hull(np.array(points))

    # Captive USB-C lead with a moulded grommet and stepped flexible boot.
    yield "grommet", "Rubber", molded(-71, -68, 16, 11, 4.5, 0.8)
    yield "boot", "Graphite", round_part(-77, -71, 4.1, 5)
    for i in range(4):
        x, r = -77 - 2.4 * i, 4.1 - i * 0.43
        yield f"neck_{i}", "Rubber", round_part(x - 0.7, x, r - 0.85, r - 0.85)
        yield f"collar_{i}", "Graphite", round_part(x - 2.4, x - 0.7, r - 0.43, r)
    yield "cord", "Rubber", round_part(-105, -86.6, 2.18, 2.18)
    yield "lamp_rim", "Alloy", molded(-18, -14, 11, 0.4, 0.2, z=23.2)
    yield "lamp", "Teal", molded(-17.5, -14.5, 9, 0.2, 0.1, z=23.5)


def socket_face(prefix, y):
    """Five lands leave two separate straight, blind rectangular holes."""
    length, width, height = SLOT
    for name, sign in (("low", -1), ("high", 1)):
        yield (
            prefix + name,
            "Insert",
            box((length / 2, y, sign * (16 + height / 4)), (length, 64, 32 - height / 2)),
        )
        edge = (PITCH + width) / 2
        yield (
            prefix + "cheek_" + name,
            "Insert",
            box((length / 2, y + sign * (32 + edge) / 2, 0), (length, 32 - edge, height)),
        )
        # Fine, flush-height witness marks beyond the ends of the slots.
        for j, dy in enumerate((-PITCH / 2, PITCH / 2)):
            yield (
                f"{prefix}mark_{name}_{j}",
                "Alloy",
                box((-0.07, y + dy, sign * 5.35), (0.14, 3.2, 0.52)),
            )
    yield prefix + "bridge", "Insert", box((length / 2, y, 0), (length, PITCH - width, height))
    for i, sign in enumerate((-1, 1)):
        yield f"{prefix}side_{i}", "Graphite", box((10, y + sign * 33, 0), (22, 2, 64))
        yield f"{prefix}rim_{i}", "Graphite", box((10, y, sign * 33), (22, 68, 2))


def outlet():
    # The terminal box and foot are mounted on the desk. The back wall
    # closes both pairs of slots, 4 mm past a fully seated blade.
    yield "body", "Graphite", molded(21, 56, 182, 136, 9, 2, 46, -11)
    yield "foot", "Alloy", molded(5, 66, 184, 16, 5, 2, 46, -87)
    yield "upper", "Panel", molded(-1.3, 21, 182, 23, 5, 1.8, 46, 45.5)
    yield "lower", "Panel", molded(-1.3, 21, 182, 45, 5, 1.8, 46, -56.5)
    for i, (y, width) in enumerate(((-39.5, 11), (46, 24), (131.5, 11))):
        yield f"frame_{i}", "Panel", molded(-1.3, 21, width, 68, 3, 1.2, y)
    for y in (-35, 127):
        for z in (-66, 46):
            tag = f"fastener_{y + 35}_{z + 66}"
            yield tag, "Alloy", round_part(-2, -1.3, 2.6, 3.2, y, z)
            yield tag + "_slot", "Graphite", box((-2.1, y, z), (0.2, 3.5, 0.65))
    yield from socket_face("free_", 0)
    yield from socket_face("used_", 92)
    # An installed compact supply on the neighbouring outlet. Its blades,
    # plug body and the tongue inside its USB port are solid too.
    for i, sign in enumerate((-1, 1)):
        y = 92 + sign * PITCH / 2
        yield f"occupied_blade_{i}", "Nickel", box((8.4, y, 0), (17.2, 1.55, 6.35))
    yield "occupied", "Graphite", molded(-35, -0.2, 39, 44, 7, 1.8, 92)
    yield "occupied_ring", "Alloy", molded(-36, -35, 36, 41, 5.5, y=92)
    for i, sign in enumerate((-1, 1)):
        yield f"port_lip_{i}", "Graphite", molded(-42, -36, 36, 18, 3, 0.65, 92, sign * 11.5)
        yield f"port_end_{i}", "Graphite", box((-39, 92 + sign * 13, 0), (6, 10, 5))
    yield "port_tongue", "Teal", box((-38.6, 92, -1), (5.2, 13, 1.6))
    yield "indicator", "Teal", molded(-42.2, -42, 7, 1.5, 0.7, y=92, z=12)


def materials(stage, visual):
    result = {}
    for name, (rgb, roughness, metallic, static, dynamic) in FINISH.items():
        path = ("/World/Looks/" if visual else "/Surfaces/") + name
        mat = UsdShade.Material.Define(stage, path)
        if visual:
            shader = UsdShade.Shader.Define(stage, path + "/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        else:
            surface = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            surface.CreateStaticFrictionAttr(static)
            surface.CreateDynamicFrictionAttr(dynamic)
            surface.CreateRestitutionAttr(0)
        result[name] = mat
    return result


def mass_properties(prim, pieces):
    # Effective density for the enclosed electronics and shell, separately
    # accounting for the denser metal blades and overmoulded cable.
    densities = {"Nickel": 8500, "Alloy": 2700, "Rubber": 1120, "Graphite": 1060}
    parts = []
    for _, finish, mesh in pieces:
        solid = mesh.copy().apply_scale(0.001)
        solid.density = densities.get(finish, 470)
        parts.append(solid)
    total = sum(s.mass for s in parts)
    center = sum(s.mass * s.center_mass for s in parts) / total
    inertia = sum(
        s.moment_inertia_frame(trimesh.transformations.translation_matrix(center)) for s in parts
    )
    diagonal, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(total)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*diagonal))
    mass.CreatePrincipalAxesAttr(
        Gf.Quatf(Gf.Matrix3d(axes.T.tolist()).ExtractRotation().GetQuat())
    )


def build(visual, objects):
    stage = layer()
    if visual:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        UsdGeom.Xform.Define(stage, "/World/Objects")
    else:
        source = Sdf.Layer.FindOrOpen(str(MODELS / "pull_jenga_block_physics.usdc"))
        Sdf.CopySpec(source, "/Table", stage.GetRootLayer(), "/Table")
        table = stage.GetPrimAtPath("/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        for part in table.GetChildren():
            if part.HasAPI(UsdPhysics.CollisionAPI):
                physx(part, "Collision", "contactOffset", 0.00025)
                physx(part, "Collision", "restOffset", 0.0)
    finishes = materials(stage, visual)
    for name, xyz, pieces in objects:
        path = ("/World/Objects/" if visual else "/") + name
        root = UsdGeom.Xform.Define(stage, path)
        root.AddTranslateOp().Set(mm(xyz))
        root.AddOrientOp().Set(Gf.Quatf(1))
        if not visual:
            prim = root.GetPrim()
            physx(prim, "ContactReport", "threshold", 0.0)
            if name == "charger":
                rigid = UsdPhysics.RigidBodyAPI.Apply(prim)
                rigid.CreateRigidBodyEnabledAttr(True)
                rigid.CreateKinematicEnabledAttr(False)
                physx(prim, "RigidBody", "sleepThreshold", 0.0)
                prim.CreateAttribute(
                    "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False
                ).Set(False)
                mass_properties(prim, pieces)
        for key, finish, solid in pieces:
            mesh = UsdGeom.Mesh.Define(stage, f"{path}/{key}")
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.AddScaleOp().Set(Gf.Vec3f(0.001))
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(solid.vertices.astype("f")))
            mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(solid.bounds.astype("f")))
            mesh.CreateFaceVertexCountsAttr([3] * len(solid.faces))
            mesh.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(solid.faces.flatten().astype("i"))
            )
            part = mesh.GetPrim()
            binding = UsdShade.MaterialBindingAPI.Apply(part)
            if visual:
                mesh.CreateDisplayColorAttr([FINISH[finish][0]])
                binding.Bind(finishes[finish])
            else:
                UsdPhysics.CollisionAPI.Apply(part).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(part).CreateApproximationAttr("convexHull")
                physx(part, "Collision", "contactOffset", 0.00025)
                physx(part, "Collision", "restOffset", 0.0)
                binding.Bind(finishes[finish], materialPurpose="physics")
    output = MODELS / ("plug_charger.usdc" if visual else "plug_charger_physics.usdc")
    # Crate field order can vary when copying the studio table. Avoid
    # rewriting a binary layer whose authored USD is already identical.
    existing = Sdf.Layer.FindOrOpen(str(output)) if output.exists() else None
    layer_out = stage.GetRootLayer()
    if not existing or existing.ExportToString() != layer_out.ExportToString():
        layer_out.Export(str(output))


if __name__ == "__main__":
    objects = (("charger", START, list(adapter())), ("receptacle", SOCKET, list(outlet())))
    for visual in (True, False):
        build(visual, objects)
