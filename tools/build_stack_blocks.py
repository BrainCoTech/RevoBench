"""Rebuild the display meshes, material maps and rigid bodies for stack_blocks.

Geometry is specified in millimetres, with +Z up and the index mark facing +Y.
The original prim names are part of the viewer's tactile target menu.
"""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import trimesh
from build_common import layer, physx
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
MODELS = ROOT / "models"
TABLE = 822.5
SEGMENTS = 80
SECTOR = 10
TILE = 640
UV_SCALE = 0.92


@dataclass(frozen=True)
class Block:
    name: str
    wood: str
    width: float
    height: float
    bevel: float
    density: float
    xy: tuple[float, float]
    color: tuple[int, int, int]
    cylindrical: bool = False


BLOCKS = (
    Block("object_0_primitive_cube", "Maple", 56, 56, 2.8, 700, (50, 630), (229, 183, 123)),
    Block("object_1_primitive_cube", "Beech", 43, 43, 2.3, 710, (-6, 503), (201, 129, 81)),
    Block(
        "object_2_primitive_cylinder", "Walnut", 49, 62, 2.25, 665, (184, 558),
        (141, 85, 52), cylindrical=True,
    ),
)


def solid(block):
    """One closed convex mesh per piece, shared by rendering and contact."""
    r, h, d = block.width / 2, block.height / 2, block.bevel
    if block.cylindrical:
        profile = [(0, -h), (r - d, -h), (r, d - h), (r, h - d), (r - d, h), (0, h)]
        shape = trimesh.creation.revolve(profile, sections=SEGMENTS)
        # Half a step puts an ordinary barrel facet on the desk at reset.
        shape.apply_transform(trimesh.transformations.rotation_matrix(np.pi / SEGMENTS, [0, 0, 1]))
    else:
        signs = np.array(list(product((-1, 1), repeat=3)))
        points = np.vstack([signs * size for size in (r - d + d * np.eye(3))])
        shape = trimesh.convex.convex_hull(points)
    shape.apply_scale(0.001)
    shape.density = block.density
    return shape


def hulls(block, shape):
    """Partition the round solid without changing its outer surface.

    A single high-resolution hull gets decimated during PhysX cooking. Eight
    radial sectors share just their cut faces. Each has 46 vertices, all
    taken from the display mesh, including the two end-face centres.
    """
    if not block.cylindrical:
        yield "geometry", shape
        return
    x, y, _ = shape.vertices.T
    step = np.floor(np.arctan2(y, x) * SEGMENTS / (2 * np.pi)).astype(int)
    centre = (x == 0) & (y == 0)
    for i in range(SEGMENTS // SECTOR):
        start = i * SECTOR - SECTOR // 2
        inside = (step - start) % SEGMENTS <= SECTOR
        yield f"sector_{i}", trimesh.convex.convex_hull(shape.vertices[centre | inside])


def add_body(stage, path, block):
    body = UsdGeom.Xform.Define(stage, path)
    q = Gf.Quatf(1)
    support = block.height / 2
    if block.cylindrical:
        # Local +Z (painted end) points along -X toward the maple base; index stripe faces +Y.
        q = Gf.Quatf(2**-0.5, 0, -(2**-0.5), 0)
        support = block.width / 2 * np.cos(np.pi / SEGMENTS)
    body.AddTranslateOp().Set(Gf.Vec3d(*block.xy, TABLE + support) * 0.001)
    body.AddOrientOp().Set(q)
    body.GetPrim().SetDisplayName(block.wood + (" cylinder" if block.cylindrical else " cube"))
    return body.GetPrim()


def add_mesh(body, name, shape):
    mesh = UsdGeom.Mesh.Define(body.GetStage(), body.GetPath().AppendChild(name))
    mesh.CreateSubdivisionSchemeAttr("none")
    # Cook the hull in millimetres. With metre-sized point coordinates the
    # cooker's absolute plane tolerance merges neighbouring barrel facets.
    mesh.AddScaleOp().Set(Gf.Vec3f(0.001))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((1000 * shape.vertices).astype("f")))
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy((1000 * shape.bounds).astype("f")))
    mesh.CreateFaceVertexCountsAttr([3] * len(shape.faces))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(shape.faces.flatten().astype("i")))
    return mesh


def physics(shapes):
    stage = layer()
    # Other tasks reference this exact /Table. Copy the identical studio table
    # from a standalone model so a clean rebuild needs no previous output.
    table = Sdf.Layer.FindOrOpen(str(MODELS / "pull_jenga_block_physics.usdc"))
    Sdf.CopySpec(table, "/Table", stage.GetRootLayer(), "/Table")
    wood = UsdShade.Material.Define(stage, "/SatinWood")
    surface = UsdPhysics.MaterialAPI.Apply(wood.GetPrim())
    surface.CreateStaticFrictionAttr(0.60)
    surface.CreateDynamicFrictionAttr(0.50)
    surface.CreateRestitutionAttr(0.05)
    for block, shape in zip(BLOCKS, shapes, strict=True):
        body = add_body(stage, "/" + block.name, block)
        rigid = UsdPhysics.RigidBodyAPI.Apply(body)
        rigid.CreateRigidBodyEnabledAttr(True)
        rigid.CreateKinematicEnabledAttr(False)
        physx(body, "RigidBody", "sleepThreshold", 0.0)
        physx(body, "ContactReport", "threshold", 0.0)
        gravity = body.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False)
        gravity.Set(False)

        # All three reflection planes are symmetries, so the body axes are
        # principal axes. Integrate the mesh including the removed bevels.
        mass = UsdPhysics.MassAPI.Apply(body)
        mass.CreateDensityAttr(block.density)
        mass.CreateMassAttr(shape.mass)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*np.diag(shape.moment_inertia)))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1))
        for name, piece in hulls(block, shape):
            geom = add_mesh(body, name, piece).GetPrim()
            UsdPhysics.CollisionAPI.Apply(geom).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(geom).CreateApproximationAttr("convexHull")
            physx(geom, "Collision", "contactOffset", 0.00025)
            physx(geom, "Collision", "restOffset", 0.0)
            UsdShade.MaterialBindingAPI.Apply(geom).Bind(wood, materialPurpose="physics")
    # Normalize field order after CopySpec for byte-reproducible crate output.
    output = Sdf.Layer.CreateAnonymous()
    output.ImportFromString(stage.GetRootLayer().ExportToString())
    output.Export(str(MODELS / "stack_blocks_physics.usdc"))


def surface_coordinates(block, face):
    """Inverse of the atlas mapping, in mm. Both ends include the bevel."""
    r, h, d = block.width / 2, block.height / 2, block.bevel
    width = 4 if face == "side" else 1
    u, v = np.meshgrid(
        (np.arange(width * TILE, dtype="f") + 0.5) / TILE - width / 2,
        (np.arange(TILE, dtype="f") + 0.5) / TILE - 0.5,
    )
    u, v = u / UV_SCALE, v / UV_SCALE
    if face != "side":
        x, y = u * block.width, v * block.width
        if block.cylindrical:
            cut = np.maximum(0, np.hypot(x, y) - (r - d))
        else:
            cut = np.maximum(0, abs(x) - (r - d)) + np.maximum(0, abs(y) - (r - d))
        return x, y, (h - cut) * (1 if face == "top" else -1)

    if block.cylindrical:
        t = u * (np.pi / 2)
        return -r * np.sin(t), r * np.cos(t), v * block.height
    # Unwrap +Y, -X, -Y, +X in order. Split the vertical bevel between
    # neighbouring faces so a fibre continues across the cut.
    u += 2
    t = (u % 1 - 0.5) * block.width
    cut = np.maximum(0, abs(t) - (r - d)) / 2
    a, b = t - np.sign(t) * cut, r - cut
    side = np.floor(u).astype(int) % 4
    return np.choose(side, [-a, -b, a, b]), np.choose(side, [b, -a, -b, a]), v * block.height


def grain(block, index, xyz):
    """Sample a continuous piece of timber, from growth rings down to pores."""
    x, y, z = xyz
    rng = np.random.default_rng(731 + index)
    field = rng.standard_normal((128, 128, 48), dtype="f")

    def noise(a, b, across, along):
        return map_coordinates(field, (a / across, b / across, z / along), order=1, mode="grid-wrap")

    # A slightly skewed log axis gives cathedral grain on the sawn faces.
    a = x + 0.065 * z + 0.65 * np.sin(0.09 * y + 0.05 * z) + 0.32 * noise(x, y, 8, 17)
    b = y - 0.043 * z + 0.42 * np.cos(0.14 * x - 0.06 * z) + 0.26 * noise(y, x, 6, 19)
    radius = np.hypot(a + (38, 24, 32)[index], b + (13, -9, -16)[index])
    cycle = radius / (2.35, 2.8, 3.1)[index] + 0.27 * np.sin(0.45 * radius)
    cycle += 0.12 * noise(a, b, 4.2, 17) + 0.025 * noise(a, b, 0.65, 8)
    latewood = np.exp(-((cycle % 1 - 0.6) / 0.11) ** 2)
    figure = 7.5 * noise(a, b, 5.5, 16) + 4 * noise(b, a, 1.15, 11)
    figure += 5 * np.sin(2 * np.pi * cycle) - 13 * latewood
    fibres = noise(a, b, 0.17, 5.0)
    pores = np.maximum(0, noise(b, a, 0.095, 1.45) - 0.82)
    tone = (figure + 7 * fibres - 23 * pores) * (0.82, 0.93, 1.25)[index]
    tone += 2.4 * noise(x, y, 0.09, 0.12)
    rgb = np.array(block.color, dtype="f") + tone[..., None] * np.array([0.93, 1, 0.84], dtype="f")
    roughness = 0.415 + 0.035 * latewood - 0.025 * fibres + 0.10 * pores
    return rgb, roughness


def paint(block, face, xyz, rgb, roughness):
    """Flush printed marks, including a witness stripe visible after stacking."""
    x, y, z = xyz
    if face == "bottom":
        return
    if face == "top":
        radius = block.width / 2 - block.bevel - (3.4 if block.cylindrical else 1.4)
        ring = abs(np.hypot(x, y) - radius) < 1.05
        u, v = x / radius, y / radius
        shaft = (abs(u) < 0.126) & (v > -0.34) & (v < 0.19)
        head = (v >= 0.16) & (abs(u) < (0.71 - v) * 0.79)
        main = ring | shaft | head
        accent = np.hypot(u, v + 0.60) < 0.136
    else:
        limit = block.height / 2 - block.bevel - 4.5
        front = y > 0
        stripe = front & (np.hypot(x, z - np.clip(z, -limit, limit)) < 2.35)
        main = stripe & (z > -limit + 4.5)
        accent = stripe & (z < -limit + 2.5)
    ink = (255, 232, 177) if block.cylindrical else (12, 78, 82)
    for mask, pigment in [(main, ink), (accent, (221, 74, 35))]:
        rgb[mask] = 0.06 * rgb[mask] + 0.94 * np.array(pigment)
        roughness[mask] = 0.32


def textures():
    # Each row has two end faces and a single continuous strip around the sides.
    atlas = np.empty((len(BLOCKS) * TILE, 6 * TILE, 4), dtype=np.uint8)
    for i, block in enumerate(BLOCKS):
        row = atlas[i * TILE : (i + 1) * TILE]
        for col, face in enumerate(("top", "bottom", "side")):
            xyz = surface_coordinates(block, face)
            rgb, roughness = grain(block, i, xyz)
            paint(block, face, xyz, rgb, roughness)
            panel = row[:, col * TILE : col * TILE + rgb.shape[1]]
            panel[:, :, :3] = np.clip(rgb, 0, 255)
            panel[:, :, 3] = np.clip(roughness * 255, 0, 255)
    folder = ROOT / "textures"
    Image.fromarray(atlas[::-1, :, :3]).save(
        folder / "stack_blocks_color.jpg", quality=96, subsampling=0
    )
    Image.fromarray(atlas[::-1, :, 3]).save(folder / "stack_blocks_roughness.jpg", quality=92)


def shading(mesh, block, index, shape):
    """Face-varying UVs keep the actual mesh welded at every texture seam."""
    x, y, z = (1000 * shape.triangles).transpose(2, 0, 1)
    normals = np.repeat(shape.face_normals[:, None, :], 3, axis=1)
    side = abs(normals[:, 0, 2]) < 0.1
    if block.cylindrical:
        u = np.arctan2(-x, y) * (2 / np.pi) + 2
        # Smooth only around the circumference. Leave both rims sharp.
        curved = abs(normals[:, 0, 2]) < 0.99
        radial = np.stack((x[curved], y[curved]), axis=2)
        normals[curved, :, :2] = radial / np.linalg.norm(radial, axis=2, keepdims=True)
        normals[curved, :, 2] = np.sign(normals[curved, :, 2])
        normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    else:
        face = np.argmax(np.stack((y, -x, -y, x)), axis=0)
        u = face + 0.5 + np.choose(face, [-x, -y, x, y]) / block.width
    seam = np.ptp(u, axis=1) > 2
    u[seam] += 4 * (u[seam] < 2)
    u = np.where(
        side[:, None], 4 + (u - 2) * UV_SCALE, 0.5 + (z < 0) + x * UV_SCALE / block.width
    )
    v = index + 0.5 + np.where(side[:, None], z / block.height, y / block.width) * UV_SCALE
    uv = np.column_stack((u.ravel() / 6, v.ravel() / len(BLOCKS)))
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set(Vt.Vec2fArray.FromNumpy(uv.astype("f")))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3).astype("f")))
    mesh.SetNormalsInterpolation("faceVarying")


def finish(stage):
    path = "/World/Looks/Hardwood"
    mat = UsdShade.Material.Define(stage, path)
    types = Sdf.ValueTypeNames
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", types.String).Set("st")
    st = reader.CreateOutput("result", types.Float2)
    surface = UsdShade.Shader.Define(stage, path + "/Satin")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("metallic", types.Float).Set(0.0)
    for name, space, channel, target, kind in [
        ("color", "sRGB", "rgb", "diffuseColor", types.Color3f),
        ("roughness", "raw", "r", "roughness", types.Float),
    ]:
        tex = UsdShade.Shader.Define(stage, path + "/" + name)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", types.Asset).Set(Sdf.AssetPath(f"../textures/stack_blocks_{name}.jpg"))
        tex.CreateInput("sourceColorSpace", types.Token).Set(space)
        tex.CreateInput("st", types.Float2).ConnectToSource(st)
        output = tex.CreateOutput(channel, types.Float3 if channel == "rgb" else types.Float)
        surface.CreateInput(target, kind).ConnectToSource(output)
    mat.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", types.Token))
    return mat


def display(shapes):
    stage = layer()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.Scope.Define(stage, "/World/Looks")
    UsdGeom.Xform.Define(stage, "/World/Objects")
    wood = finish(stage)
    for index, (block, shape) in enumerate(zip(BLOCKS, shapes, strict=True)):
        body = add_body(stage, "/World/Objects/" + block.name, block)
        mesh = add_mesh(body, "geometry", shape)
        shading(mesh, block, index, shape)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(wood)
    stage.GetRootLayer().Export(str(MODELS / "stack_blocks.usdc"))


if __name__ == "__main__":
    meshes = [solid(block) for block in BLOCKS]
    textures()
    display(meshes)
    physics(meshes)
