"""Build the scrub-cup-interior scene with the original mug and a round bottle brush.

Run from any directory. Uses the Public studio, stack blocks table and robot.
"""

import hashlib
from itertools import pairwise
from pathlib import Path

import numpy as np
from build_precision_weighing import layer, physx
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "src/revobench"
M = ROOT / "models"
TASK = "daily_tabletop_scrub_cup_interior"

# Public workbench origin in studio.usdc (metres).
ORIGIN = np.array([0.0, 0.60, 0.8225])

# Initial table-top pose for the mug (metres, relative to workbench origin).
MUG_TABLE_XYZ = np.array([-0.14, -0.06, 0.0004])
MUG_RPY_DEG = (0.0, 0.0, 0.0)
MUG_OFFSET = np.array([-0.008857000000000004, 0.0173395, -0.000532])

# The axis runs from the grip end to the centre of the rounded tip (+Z).
# Each convex section meets the next on its exact boundary ring. The narrow
# channels between rows model the exposed surface of a dense bottle brush.
# Cook each frustum independently. Larger multi-ring convex hulls lose
# vertices during PhysX cooking even when they meet the vertex count limit.
SIDES = 16
HANDLE = [(0, 9.8), (3, 10), (123, 10)]
SHOULDER = [(135, 13), (142, 18)]
ROWS = [(z, 17.2 if z % 6 == 1 else 18) for z in range(145, 191, 3)]
TIP = [(194, 17.5), (199, 15.5), (205, 12)]
PROFILE = HANDLE + SHOULDER + ROWS + TIP
SECTIONS = list(pairwise(PROFILE))

# When placed on the table, a flat of each supporting ring makes contact.
# Use the mug's 0.4 mm release clearance at both ends.
FLAT = np.cos(np.pi / SIDES)
SLOPE = np.arctan2((18 - 10) * FLAT, 142 - 3)
TAIL = 10 * FLAT * np.cos(SLOPE) - 3 * np.sin(SLOPE)
BRUSH_TABLE_XYZ = np.array([0.030278, -0.081, 0.0004 + TAIL * 0.001])
BRUSH_RPY_DEG = (0.0, 90 - np.degrees(SLOPE), 5.0)

MUG_MASS_KG = 0.350  # 025_mug/usd_decomposition_linux/config.yaml
BRUSH_MASS_KG = 0.064  # 38 g moulded polypropylene grip + 26 g core and tufts
FRICTION = (0.95, 0.85, 0.0)  # static, dynamic, restitution

# Bench2Dex/Assets bf65215f844d1fca30750e4cc70d7266650abf0a.
ASSETS = {
    "025_mug/textured.usd": "4259ddd477face970f8e97acccc9f9d97b3dd219fff3ca7a45579641192a40b7",
    "025_mug/texture_map.png": "1131a0ee591d59e0a77e55ff9d72aeac07af76a0f9ed09cbd01489498649ef1f",
}


def brush_inertia():
    """Integrate two bulk densities along the faceted solid, in SI units."""
    # Three quadrature nodes integrate all polynomials through degree four.
    t, w = np.polynomial.legendre.leggauss(3)
    axial = radial = first = 0.0
    for mass, parts in [(0.038, HANDLE), (0.026, PROFILE[len(HANDLE) - 1 :])]:
        p = np.asarray(parts) * 0.001
        delta = np.diff(p, axis=0)
        z, r = (p[:-1, :, None] + delta[:, :, None] * (t + 1) / 2).transpose(1, 0, 2)
        volume = delta[:, 0:1] * r**2 * w
        dm = mass * volume / volume.sum()
        first += (dm * z).sum()
        axial += (dm * z**2).sum()
        radial += (dm * r**2).sum() * (2 + np.cos(2 * np.pi / SIDES)) / 6
    center = first / BRUSH_MASS_KG
    transverse = axial - BRUSH_MASS_KG * center**2 + radial / 2
    return Gf.Vec3f(0, 0, center), Gf.Vec3f(transverse, transverse, radial)


def brush_finish(stage, mesh, rings, xy):
    """Paint dense nylon tuft ends on the same envelope sampled by MT."""
    from PIL import Image

    # Cylindrical unwrap, 8 texels/mm. The two solid swatches below the
    # bristles cover the moulded grip and collar. Keep the azimuth periodic.
    width, height = 896, 864
    z, u = np.mgrid[:height, :width]
    z = (z + 0.5) / 8 + 100
    u = (u + 0.5) / width
    rng = np.random.default_rng(27)
    row = np.rint((z - 142) / 6)
    x = (u * 32 + 0.5 * row) % 1 - 0.5
    y = (z - 142) / 6 - row
    # Bundles catch more light at the centre than between adjacent tufts.
    distance = np.hypot(x, y)
    roots = np.clip((0.54 - distance) * 7, 0, 1)
    grain = rng.normal(0, 0.09, z.shape)
    fibres = np.cos(u * (2 * np.pi * 256) + 5 * x * y + grain * 4)
    light = np.clip(0.56 + 0.43 * roots + 0.09 * fibres + grain, 0.23, 1.15)
    tint = np.where((row % 3 == 0)[..., None], [52, 185, 174], [233, 248, 241])
    color = light[..., None] * tint
    color[z < 135] = [32, 146, 142]
    color[z < 122] = [242, 158, 42]
    texture = M / "scrub_cup_source" / "round_brush.png"
    Image.fromarray(color[::-1].clip(0, 255).astype(np.uint8)).save(texture)

    uv = []
    for (a, _), (b, _) in pairwise(rings):
        lower, upper = (a - 100) / 108, (b - 100) / 108
        if a < 123:
            lower, upper = 0.04, 0.17
        elif a < 135:
            lower, upper = 0.23, 0.30
        for j in range(SIDES):
            left, right = j / SIDES, (j + 1) / SIDES
            uv.extend([(left, lower), (right, lower), (right, upper)])
            uv.extend([(left, lower), (right, upper), (left, upper)])
    for j in range(1, SIDES - 1):
        uv.extend([xy[i] * 0.06 + [0.5, 0.1] for i in (0, j + 1, j)])
        uv.extend([xy[i] * 0.11 + [0.5, 0.69] for i in (0, j, j + 1)])
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray)
    st.SetInterpolation("faceVarying")
    st.Set(np.asarray(uv, np.float32))

    mat = UsdShade.Material.Define(stage, "/World/materials/brush_mat")
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.68)
    reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("uv"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    tex = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("color"))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./scrub_cup_source/round_brush.png")
    )
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )
    mat.CreateSurfaceOutput().ConnectToSource(
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def surface(stage, path, rings, paint=False):
    """Triangulate a closed surface of revolution with shared ring vertices."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    azimuth = 2 * np.pi * (np.arange(SIDES) + 0.5) / SIDES
    xy = np.column_stack((np.cos(azimuth), np.sin(azimuth)))
    points = np.vstack([np.column_stack((xy * r, np.full(SIDES, z))) for z, r in rings])
    faces = []
    for i in range(len(rings) - 1):
        for j in range(SIDES):
            a, b = i * SIDES + j, i * SIDES + (j + 1) % SIDES
            faces.extend([(a, b, b + SIDES), (a, b + SIDES, a + SIDES)])
    end = len(points) - SIDES
    for j in range(1, SIDES - 1):
        faces.extend([(0, j + 1, j), (end, end + j, end + j + 1)])
    mesh.CreatePointsAttr((points * 0.001).astype(np.float32))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(np.asarray(faces, np.int32).ravel())
    mesh.CreateSubdivisionSchemeAttr("none")
    if paint:
        # Smooth the polymer around the axis but retain crisp top and tail edges.
        normals = []
        for (z0, r0), (z1, r1) in pairwise(rings):
            normal = np.column_stack((xy * (z1 - z0), np.full(SIDES, r0 - r1)))
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            for j, a in enumerate(normal):
                b = normal[(j + 1) % SIDES]
                normals.extend([a, b, b, a, b, a])
        normals.extend(([(0, 0, -1)] * 3 + [(0, 0, 1)] * 3) * (SIDES - 2))
        mesh.SetNormalsInterpolation("faceVarying")
        mesh.CreateNormalsAttr(np.asarray(normals, np.float32))
        brush_finish(stage, mesh, rings, xy)
    return mesh.GetPrim()


def quat_from_rpy_deg(rpy_deg):
    x, y, z, w = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_quat()
    return Gf.Quatf(float(w), float(x), float(y), float(z))


def verified():
    folder = M / "scrub_cup_source"
    for name, sha in ASSETS.items():
        path = folder / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected scrub cup source file: {name}")
    return folder


def add_physx_material(stage, path, static_f, dynamic_f, restitution):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(float(static_f))
    api.CreateDynamicFrictionAttr(float(dynamic_f))
    api.CreateRestitutionAttr(float(restitution))
    return mat


def body(stage, name, xyz, rpy, mass, physical):
    path = "/" + name if physical else "/World/Objects/" + name
    obj = UsdGeom.Xform.Define(stage, path)
    obj.AddTranslateOp().Set(Gf.Vec3d(*(ORIGIN + xyz)))
    obj.AddOrientOp().Set(quat_from_rpy_deg(rpy))
    if physical:
        prim = obj.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        api = UsdPhysics.MassAPI.Apply(prim)
        api.CreateMassAttr(mass)
        if name == "brush":
            center, inertia = brush_inertia()
            api.CreateCenterOfMassAttr(center)
            api.CreateDiagonalInertiaAttr(inertia)
            api.CreatePrincipalAxesAttr(Gf.Quatf(1))
        physx(prim, "RigidBody", "sleepThreshold", 0.0)
        physx(prim, "ContactReport", "threshold", 0.0)
    return UsdGeom.Xform.Define(stage, path + "/geometry")


def collision(mesh, approximation, material):
    UsdPhysics.CollisionAPI.Apply(mesh)
    UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr(approximation)
    physx(mesh, "Collision", "contactOffset", 0.00025)
    physx(mesh, "Collision", "restOffset", 0.0)
    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(material, materialPurpose="physics")


def add_brush(stage, material=None):
    geo = body(stage, "brush", BRUSH_TABLE_XYZ, BRUSH_RPY_DEG, BRUSH_MASS_KG, material is not None)
    path = str(geo.GetPath()) + "/"
    if material is None:
        surface(stage, path + "mesh", PROFILE, paint=True)
        return
    for i, section in enumerate(SECTIONS):
        mesh = surface(stage, path + (f"handle_{i}" if i < 2 else f"tuft_{i:02d}"), section)
        collision(mesh, "convexHull", material)


def add_mug(stage, source, material=None):
    geo = body(stage, "mug", MUG_TABLE_XYZ, MUG_RPY_DEG, MUG_MASS_KG, material is not None)
    geo.AddTranslateOp().Set(Gf.Vec3d(*(-MUG_OFFSET)))
    dest = str(geo.GetPath()) + "/mesh"
    Sdf.CopySpec(source, "/textured/geometry/mesh", stage.GetRootLayer(), dest)
    mesh = stage.GetPrimAtPath(dest)
    for attr in list(mesh.GetAuthoredProperties()):
        if (
            attr.GetName()
            .lower()
            .startswith(("physx", "physics", "material:binding", "xformop", "semantic"))
        ):
            mesh.RemoveProperty(attr.GetName())
    mesh.ClearMetadata("apiSchemas")
    if material is None:
        UsdShade.MaterialBindingAPI.Apply(mesh).Bind(
            UsdShade.Material.Get(stage, "/World/materials/mug_mat")
        )
        return

    collision(mesh, "convexDecomposition", material)
    mesh.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
    for prop, kind, value in (
        ("maxConvexHulls", Sdf.ValueTypeNames.Int, 64),
        ("voxelResolution", Sdf.ValueTypeNames.Int, 500000),
        ("errorPercentage", Sdf.ValueTypeNames.Float, 2.0),
        ("shrinkWrap", Sdf.ValueTypeNames.Bool, True),
    ):
        mesh.CreateAttribute("physxConvexDecompositionCollision:" + prop, kind, custom=False).Set(
            value
        )


def write_model(data, path):
    """Avoid replacing a matching USD layer just to reorder its binary tables."""
    if path.exists():
        existing = Sdf.Layer.FindOrOpen(str(path))
        if existing and existing.ExportToString() == data.ExportToString():
            return
    if not data.Export(str(path)):
        raise OSError(f"Could not write {path}")


def physics(mug):
    stage = layer()
    table = stage.DefinePrim("/Table")
    table.GetReferences().AddReference(str(M / "stack_blocks_physics.usdc"), "/Table")
    physx(table, "ContactReport", "threshold", 0.0)

    mug_mat = add_physx_material(stage, "/MugMaterial", *FRICTION)
    brush_mat = add_physx_material(stage, "/BrushMaterial", *FRICTION)

    add_mug(stage, mug, mug_mat)
    add_brush(stage, brush_mat)

    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    spec = out.GetPrimAtPath("/Table")
    ref = spec.referenceList.GetAddedOrExplicitItems()[0]
    spec.referenceList.explicitItems = [
        Sdf.Reference("./" + Path(ref.assetPath).relative_to(M).as_posix(), ref.primPath)
    ]
    write_model(out, M / (TASK + "_physics.usdc"))


def visuals(mug):
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    UsdGeom.Scope.Define(stage, "/World/materials")
    dst = stage.GetRootLayer()

    # Copy mug material and remap texture to relative local source path.
    Sdf.CopySpec(mug, "/textured/geometry/Looks/material_0", dst, "/World/materials/mug_mat")
    mug_shader = stage.GetPrimAtPath("/World/materials/mug_mat/material_0")
    mug_shader.GetAttribute("inputs:diffuse_texture").Set(
        Sdf.AssetPath("./scrub_cup_source/025_mug/texture_map.png")
    )

    add_mug(stage, mug)
    add_brush(stage)
    write_model(dst, M / (TASK + ".usdc"))


def scene():
    path = ROOT / "scenes" / (TASK + ".usda")
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    for view, eye, look, f in [
        ("Detail", [-0.14, 1.12, 1.48], [-0.03, 0.54, 0.89], 30.0),
        ("CupDetail", [-0.15, 0.78, 1.16], [-0.15, 0.54, 0.87], 36.0),
        ("BrushDetail", [0.13, 0.67, 1.06], [0.13, 0.50, 0.833], 26.0),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + view)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(f)
        cam.CreateHorizontalApertureAttr(24.0)
        cam.CreateVerticalApertureAttr(15.0)
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {
                "position": Gf.Vec3d(-0.26, 1.18, 1.62),
                "target": Gf.Vec3d(-0.02, 0.54, 0.88),
            },
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(root)
    out.GetPrimAtPath("/World").referenceList.explicitItems = [
        Sdf.Reference("../models/studio.usdc"),
        Sdf.Reference("../models/" + TASK + ".usdc"),
    ]
    path.write_text(out.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    folder = verified()
    mug = Usd.Stage.Open(str(folder / "025_mug/textured.usd")).Flatten()
    physics(mug)
    visuals(mug)
    scene()
