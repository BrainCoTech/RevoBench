"""Build the scrub-cup-interior scene with the original mug and a round bottle brush.

Run from any directory. Uses the Public studio, stack blocks table and robot.
"""

import hashlib
from itertools import pairwise
from pathlib import Path

import numpy as np
import trimesh
from build_common import layer, physx, rigid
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
# Each frustum is cooked separately so the solver retains the channels
# between the bristle rows. The wet tuft ends form the contact envelope.
SIDES = 16
AZIMUTH = 2 * np.pi * (np.arange(SIDES) + 0.5) / SIDES
XY = np.column_stack((np.cos(AZIMUTH), np.sin(AZIMUTH)))
HANDLE = [(0, 7.6), (0.7, 9), (3, 10), (16, 10), (123, 10)]
SHOULDER = [(126, 9.1), (127, 9.6), (132, 10.4), (135, 13), (142, 18)]
ROWS = [(z, 17.2 if z % 6 == 1 else 18) for z in range(145, 191, 3)]
TIP = [(194, 17.5), (199, 15.5), (202, 12.6), (204, 9.2), (205, 5.5)]
PROFILE = HANDLE + SHOULDER + ROWS + TIP


# When placed on the table, a flat of each supporting ring makes contact.
# Use the mug's 0.4 mm release clearance at both ends.
FLAT = np.cos(np.pi / SIDES)
SLOPE = np.arctan2((18 - 10) * FLAT, 142 - 3)
TAIL = 10 * FLAT * np.cos(SLOPE) - 3 * np.sin(SLOPE)
BRUSH_TABLE_XYZ = np.array([0.030278, -0.081, 0.0004 + TAIL * 0.001])
BRUSH_RPY_DEG = (0.0, 90 - np.degrees(SLOPE), 5.0)

MUG_MASS_KG = 0.350  # 025_mug/usd_decomposition_linux/config.yaml
BRUSH_MASS_KG = 0.064  # 38 g sealed grip + 26 g ferrule, core and tufts
FRICTION = (0.95, 0.85, 0.0)  # static, dynamic, restitution

# Bench2Dex/Assets bf65215f844d1fca30750e4cc70d7266650abf0a.
ASSETS = {
    "025_mug/textured.usd": "4259ddd477face970f8e97acccc9f9d97b3dd219fff3ca7a45579641192a40b7",
    "025_mug/textures/texture_map.png": "1131a0ee591d59e0a77e55ff9d72aeac07af76a0f9ed09cbd01489498649ef1f",
}


def eyelet():
    """Bore through the tail along X, with a bevel at each opening.

    Split at both the facets of the handle and the chords of the bore.
    Each slab is convex, so cooking cannot bridge the hole.
    """
    r = 3.8
    circle = r * np.cos(np.linspace(0, np.pi, 13))
    cuts = np.unique(np.round(np.r_[10 * XY[:, 1], circle], 10))
    y, x = np.unique(np.round(10 * XY[:, 1], 10), return_index=True)
    width = abs(10 * XY[x, 0])

    for a, b in pairwise(cuts):
        inside = abs((a + b) / 2) < r
        for side in [-1, 1] if inside else [1]:
            points = []
            for u in (a, b):
                extent = np.interp(u, y, width)
                h = np.sqrt(max(0, r**2 - u**2))
                for sign in (-1, 1):
                    v = sign * extent
                    points.append((v, u, 9.5 + side * 6.5))
                    if inside:
                        points.append((v, u, 9.5 + side * (h + 0.86)))
                        points.append((v - sign * 0.86, u, 9.5 + side * h))
                    else:
                        points.append((v, u, 3))
            yield np.array(points)


def brush_parts():
    for a, b in pairwise(PROFILE):
        if a[0] == 3:
            yield from eyelet()
        else:
            yield np.vstack([np.column_stack((XY * r, np.full(SIDES, z))) for z, r in (a, b)])


def brush_inertia():
    """Integrate the 38 g sealed handle and 26 g ferrule, core and tufts."""
    pieces = [trimesh.convex.convex_hull(p * 0.001) for p in brush_parts()]
    volume = np.array([p.volume for p in pieces])
    handle = np.array([p.center_mass[2] < 0.123 for p in pieces])
    dm = np.empty_like(volume)
    for mask, mass in ((handle, 0.038), (~handle, 0.026)):
        dm[mask] = mass * volume[mask] / volume[mask].sum()
    center = np.average([p.center_mass for p in pieces], axis=0, weights=dm)
    inertia = np.zeros(3)
    for part, mass in zip(pieces, dm, strict=True):
        offset = part.center_mass - center
        inertia += mass * (np.diag(part.moment_inertia) / part.volume + offset @ offset - offset**2)
    return Gf.Vec3f(0, 0, center[2]), Gf.Vec3f(*inertia)


def surface(stage, path, points, faces):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr((points * 0.001).astype(np.float32))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(np.asarray(faces, np.int32).ravel())
    mesh.CreateSubdivisionSchemeAttr("none")
    return mesh


def add_brush(stage, material=None):
    geo = body(stage, "brush", BRUSH_TABLE_XYZ, BRUSH_RPY_DEG, BRUSH_MASS_KG, material is not None)
    path = str(geo.GetPath()) + "/"
    pieces = []
    for i, points in enumerate(brush_parts()):
        part = trimesh.convex.convex_hull(points)
        if material is not None:
            name = "handle" if part.center_mass[2] < 135 else "tuft"
            mesh = surface(stage, path + f"{name}_{i:02d}", part.vertices, part.faces)
            collision(mesh.GetPrim(), "convexHull", material)
        else:
            pieces.append(part)
    if material is None:
        shape = trimesh.util.concatenate(pieces)
        mesh = surface(stage, path + "mesh", shape.vertices, shape.faces)
        brush_finish(stage, mesh, shape)


def paint_brush():
    """Unrolled oiled ash, turned stainless and natural fibre bundles."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(8105)
    height, width = 2480, 1152
    z, u = np.mgrid[:height, :width].astype("f")
    z, u = (z + 0.5) / 10 - 3, (u + 0.5) / width

    def noise(sigma):
        a = gaussian_filter(rng.standard_normal(u.shape, dtype="f"), sigma, mode="wrap")
        return a / a.std()

    phase = np.pi * 2 * u
    grain = 7.5 * np.cos(phase) + 0.33 * np.sin(z / 18 + phase) + 0.12 * noise((50, 12))
    pore = np.maximum(0, np.cos(5 * grain)) ** 8
    value = 8 * np.sin(grain) - 13 * pore + 6 * noise((29, 1)) + 4 * noise(0)
    color = [182, 123, 68] + value[..., None] * [1, 0.85, 0.65]
    # End binding, then three shallow burnished rings ahead of the grip.
    for at in (2.8, 19, 115, 117.2, 119.4):
        color[abs(z - at) < 0.43] *= 0.58
    steel = (z >= 123) & (z < 135)
    lines = 6 * noise((0.15, 19)) + 3 * noise(0)
    color[steel] = np.array([170, 177, 174]) + lines[steel, None]
    for at in (124.1, 126.1, 132.1, 133.6):
        color[abs(z - at) < 0.32] *= 0.5

    # A tightly packed field of slightly splayed strands. The spaces
    # between tuft rows expose the deeper, less illuminated fibres.
    fibres = Image.new("L", (width, height), 56)
    draw = ImageDraw.Draw(fibres)
    for _ in range(48000):
        x = rng.integers(width)
        y = rng.integers(1370, 2480)
        length = rng.uniform(5, 30)
        slope = rng.normal(0.26 * np.cos(2 * np.pi * x / width), 0.18)
        draw.line((x, y, x + length * slope, y + length), int(rng.uniform(5, 255)), 2)
    gaps = np.cos((z - 142 + 0.23 * noise((9, 9))) * np.pi / 3)
    shade = 0.64 + np.asarray(fibres) / 410 + 0.09 * noise((7, 2)) + 0.05 * noise(0)
    shade += np.where(z < 194, 0.095 * gaps, 0)
    shade *= np.clip(0.57 + (z - 135) * 0.062, 0.5, 1)
    tuft = z >= 135
    color[tuft] = [213, 193, 151] * shade[tuft, None]
    Image.fromarray(color[::-1].clip(0, 255).astype("uint8")).save(
        M / "scrub_cup_source" / "round_brush.png"
    )


def brush_finish(stage, mesh, shape):
    tri = shape.triangles
    x, y, z = tri.transpose(2, 0, 1)
    # Put the seam on the underside. Unwrap it per triangle so no facet
    # interpolates backwards across a full turn.
    u = np.arctan2(y, -x) / (2 * np.pi) + 0.5
    u[(np.ptp(u, axis=1)[:, None] > 0.5) & (u < 0.5)] += 1
    v = (z + 3) / 248
    tip = z.min(1) == 205
    u[tip] = 0.5 + x[tip] / 112
    v[tip] = (227 + y[tip]) / 248
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    st.Set(np.column_stack((u.ravel(), v.ravel())).astype("f"))

    normals = np.repeat(shape.face_normals[:, None], 3, axis=1)
    skin = (abs(shape.face_normals[:, 2]) < 0.95) & (np.ptp(z, axis=1) > 0)
    # Preserve both the bore and its bevel. Only shade along the round
    # outside of the handle, collar and bristle channels.
    skin &= np.min(np.hypot(x, y), axis=1) >= 9.8
    radius = np.linalg.norm(tri[skin, :, :2], axis=2, keepdims=True)
    normals[skin, :, :2] = tri[skin, :, :2] / radius * np.sqrt(1 - normals[skin, :, 2:] ** 2)
    mesh.SetNormalsInterpolation("faceVarying")
    mesh.CreateNormalsAttr(normals.reshape(-1, 3).astype("f"))

    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    binding.Bind(brush_material(stage, "ash", 0.56))
    for name, mask, roughness, metallic in (
        ("ferrule", (z.mean(1) >= 123) & (z.mean(1) < 135), 0.29, 0.86),
        ("bristles", z.mean(1) >= 135, 0.93, 0.0),
    ):
        subset = binding.CreateMaterialBindSubset(name, np.flatnonzero(mask).tolist())
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(
            brush_material(stage, name, roughness, metallic)
        )


def brush_material(stage, name, roughness, metallic=0.0):
    mat = UsdShade.Material.Define(stage, "/World/materials/" + name)
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("uv"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    tex = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("color"))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./scrub_cup_source/round_brush.png")
    )
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )
    mat.CreateSurfaceOutput().ConnectToSource(
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    )
    return mat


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
    position = Gf.Vec3d(*(ORIGIN + xyz))
    rotation = quat_from_rpy_deg(rpy)
    if physical:
        obj.AddTranslateOp().Set(position)
        obj.AddOrientOp().Set(rotation)
        prim = obj.GetPrim()
        rigid(prim, mass)
        if name == "brush":
            center, inertia = brush_inertia()
            api = UsdPhysics.MassAPI(prim)
            api.CreateCenterOfMassAttr(center)
            api.CreateDiagonalInertiaAttr(inertia)
            api.CreatePrincipalAxesAttr(Gf.Quatf(1))
        physx(prim, "ContactReport", "threshold", 0.0)
    else:
        transform = Gf.Matrix4d().SetRotate(Gf.Rotation(rotation))
        obj.AddTransformOp().Set(transform.SetTranslateOnly(position))
    return UsdGeom.Xform.Define(stage, path + "/geometry")


def collision(mesh, approximation, material):
    UsdPhysics.CollisionAPI.Apply(mesh)
    UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr(approximation)
    physx(mesh, "Collision", "contactOffset", 0.00025)
    physx(mesh, "Collision", "restOffset", 0.0)
    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(material, materialPurpose="physics")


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
        Sdf.AssetPath("./scrub_cup_source/025_mug/textures/texture_map.png")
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
    paint_brush()
    physics(mug)
    visuals(mug)
    scene()
