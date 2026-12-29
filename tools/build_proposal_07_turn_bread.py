"""Build the breakfast setting from shared convex pieces in millimetres."""

import itertools
from pathlib import Path

import numpy as np
import trimesh
from build_common import layer, physx, rigid
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
M = ROOT / "models"
TASK = "proposal_07_turn_bread"
ORIGIN = np.array([0, 0.60, 0.8225])


def hull(points):
    p = np.asarray(points, float)
    h = ConvexHull(p)
    f = h.simplices.copy()
    a, b, c = p[f].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * h.equations[:, :3]).sum(1) < 0
    f[flip] = f[flip, ::-1]
    return p, f


def strip(a, b):
    # Rolled edges, including the four individual tines. Keep the working
    # face and leading bevel at their measured heights.
    points = []
    for x, y, z, w, h in (a, b):
        r = min(0.48, h * 0.55)
        for u, v in itertools.product((-1, 1), repeat=2):
            for angle in (0, np.pi / 4, np.pi / 2):
                dy = w - r + r * np.cos(angle)
                dz = h - r + r * np.sin(angle)
                points.append((x, y + u * dy, z + v * dz))
    return hull(points)


def utensil(fork):
    theta = (np.arange(16) + 0.5) * np.pi / 8

    def ring(x, r):
        return [(x, r * np.cos(t), r * np.sin(t)) for t in theta]

    profile = [(-70, 7), (-67, 10), (59, 10), (63, 8), (66, 6)]
    for a, b in itertools.pairwise(profile):
        yield hull(ring(*a) + ring(*b))
    neck = [(66, 0, 0, 5, 2), (78, 0, -2, 4, 1.7), (92, 0, -7, 6, 1.3)]
    if fork:
        neck.extend([(105, 0, -8.8, 12, 1), (113, 0, -8.8, 12, 1)])
        for y in (-9.9, -3.3, 3.3, 9.9):
            yield strip((113, y, -8.8, 2.1, 1), (134, y, -8, 1.75, 0.9))
            yield strip((134, y, -8, 1.75, 0.9), (150, y, -5, 1, 0.65))
    else:
        neck.extend(
            [
                (108, 0, -8.6, 34, 1.2),
                (160, 0, -8.6, 34, 1.2),
                (170, 0, -9.35, 32, 0.45),
            ]
        )
    for a, b in itertools.pairwise(neck):
        yield strip(a, b)


def plate():
    theta = np.arange(64) * np.pi / 32

    def point(t, r, z):
        return r * np.cos(t), r * np.sin(t), z

    yield hull([point(t, 80, z) for t in theta for z in (0, 2)])
    yield hull([point(t, 102, z) for t in theta for z in (2, 5)])
    for t in theta:
        yield hull(
            [
                point(a, r, z)
                for a in (t, t + np.pi / 32)
                for r, z in [(102, 2), (102, 5), (119, 10), (119, 6)]
            ],
        )


# The long straight sides of the loaf come from the tin. The exposed top
# rises above the shoulders, slightly off-centre. +X is the blade entry.
OUTLINE = np.array(
    [
        (-43, -45),
        (43, -45),
        (48, -43),
        (50, -38),
        (50, 26),
        (48.5, 34),
        (44, 39),
        (34, 44),
        (16, 48),
        (-4, 49),
        (-24, 46.7),
        (-39, 41.5),
        (-47, 35.5),
        (-50, 27),
        (-50, -38),
        (-48, -43),
    ]
)


def toast():
    # A single convex slice, with two tapered 3 mm cut shoulders.
    points = []
    for z, scale in [(-10, 0.92), (-7, 1), (7, 1), (10, 0.92)]:
        points.extend((x, y, z) for x, y in OUTLINE * scale)
    yield hull(points)


def mass_properties(prim, mass, parts, head_mass):
    """Integrate each closed solid, then shift to the combined mass centre.

    The steel is formed sheet, so use the head's mass, not the density of
    solid steel throughout the rolled envelope. The grip includes the tang.
    """
    rigid(prim, mass)
    solids = [trimesh.Trimesh(p * 0.001, f, process=False) for p, f in parts]
    volume = np.array([item.volume for item in solids])
    assert np.all(volume > 0)
    weights = mass * volume / volume.sum()
    if head_mass:
        weights[:4] = (mass - head_mass) * volume[:4] / volume[:4].sum()
        weights[4:] = head_mass * volume[4:] / volume[4:].sum()
    center = np.average([item.center_mass for item in solids], axis=0, weights=weights)
    tensor = np.zeros((3, 3))
    for item, weight in zip(solids, weights, strict=True):
        delta = item.center_mass - center
        tensor += weight * (
            item.moment_inertia / item.volume + np.eye(3) * (delta @ delta) - np.outer(delta, delta)
        )
    values, axes = np.linalg.eigh(tensor)
    axes[:, 0] *= np.linalg.det(axes)
    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    api = UsdPhysics.MassAPI(prim)
    api.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
    api.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))


def build(physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(M / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        mat = UsdShade.Material.Define(stage, "/Kitchen")
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(0.95)
        api.CreateDynamicFrictionAttr(0.85)
        api.CreateRestitutionAttr(0.0)
        metal = UsdShade.Material.Define(stage, "/Steel")
        steel = UsdPhysics.MaterialAPI.Apply(metal.GetPrim())
        steel.CreateStaticFrictionAttr(0.30)
        steel.CreateDynamicFrictionAttr(0.25)
        steel.CreateRestitutionAttr(0.0)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    prefix = "" if physical else "/World"
    UsdGeom.Xform.Define(stage, prefix + "/Objects")
    for name, mass, pos, yaw, parts in [
        ("plate", 0.36, (0, 40, 0.25), 0, plate()),
        ("bread", 0.047, (31, 40, 15.55), 0, toast()),
        ("fork", 0.05, (-195, -145, 10.1), -5, utensil(True)),
        ("spatula", 0.072, (195, -145, 10.1), 185, utensil(False)),
    ]:
        parts = list(parts)
        path = prefix + "/Objects/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        position = Gf.Vec3d(*(ORIGIN + np.array(pos) * 0.001))
        angle = np.deg2rad(yaw / 2)
        rotation = Gf.Quatf(float(np.cos(angle)), 0, 0, float(np.sin(angle)))
        if physical:
            obj.AddTranslateOp().Set(position)
            obj.AddOrientOp().Set(rotation)
            prim = obj.GetPrim()
            if name == "plate":
                rigid(prim, mass)
            else:
                mass_properties(prim, mass, parts, {"fork": 0.011, "spatula": 0.031}.get(name))
            physx(prim, "ContactReport", "threshold", 0.0)
            for j, (p, f) in enumerate(parts):
                m = define_mesh(stage, path + f"/part{j}", p * 0.001, f).GetPrim()
                UsdPhysics.CollisionAPI.Apply(m)
                UsdPhysics.MeshCollisionAPI.Apply(m).CreateApproximationAttr("convexHull")
                physx(m, "Collision", "contactOffset", 0.00025)
                physx(m, "Collision", "restOffset", 0.0)
                UsdShade.MaterialBindingAPI.Apply(m).Bind(
                    metal if name in ("fork", "spatula") and j >= 4 else mat,
                    materialPurpose="physics",
                )
        else:
            transform = Gf.Matrix4d().SetRotate(Gf.Rotation(rotation))
            obj.AddTransformOp().Set(transform.SetTranslateOnly(position))
            p, f = zip(*parts)
            offsets = np.cumsum([0] + list(map(len, p)))
            mesh = define_mesh(
                stage,
                path + "/mesh",
                np.vstack(p) * 0.001,
                np.vstack([v + i for v, i in zip(f, offsets)]),
            )
            unwrap(stage, name, mesh, parts)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    if physical:
        out.GetPrimAtPath("/Table").referenceList.explicitItems = [
            Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
        ]
    out.Export(str(M / (TASK + ("_physics" if physical else "") + ".usdc")))


def define_mesh(stage, path, points, faces):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    return mesh


def paint_atlas():
    """Two independent cut faces, a strip of crust, wood, sheet steel and glaze."""
    rng = np.random.default_rng(730)
    atlas = np.empty((2048, 2048, 3), np.uint8)
    y, x = (np.mgrid[:1024, :1024].astype("f") + 0.5) / 1024 - 0.5

    def field(sigma, shape=x.shape):
        a = gaussian_filter(rng.standard_normal(shape, dtype=np.float32), sigma, mode="wrap")
        return a / a.std()

    def store(row, col, rgb):
        h, w = rgb.shape[:2]
        atlas[row : row + h, col : col + w] = rgb.clip(0, 255)

    # Bake irregular gas cells at several scales. Light rims and a darker
    # far wall give the cut pores depth even after mip filtering.
    edge = np.minimum.reduce(
        [-(a * x * 108 + b * y * 108 + c) for a, b, c in ConvexHull(OUTLINE).equations]
    )
    for side in (0, 1):
        cells = np.zeros_like(x)
        for size, cut, contrast in [(1.2, 0.86, 36), (3.3, 1.14, 48), (7, 1.65, 58)]:
            noise = field(size) + 0.23 * field(0.7 * size)
            void = ((noise - cut) * 2.1).clip(0, 1)
            cells += contrast * (0.49 * np.roll(void, 2, axis=0) - 1.34 * void)
        burnt = 0.14 * field(42) + 0.08 * field(11) + 0.05 * field(2)
        # The first side is honey coloured, the contact side is more toasted.
        burnt += 0.29 + 0.28 * side + 0.17 * np.exp(-(((edge - 9) / 6) ** 2))
        if side:
            line = np.cos(2 * np.pi * (6.4 * x - 3.5 * y + 0.011 * field(8)))
            burnt += 0.28 * np.maximum(line, 0) ** 5
        rim = ((6.2 - edge + 0.36 * field(5) + 0.5 * field(19)) / 1.6).clip(0, 1)
        crumb = [255, 225, 161] - burnt[..., None] * [69, 118, 119]
        crust = [162, 78, 28] + (8 * field(32) + 10 * field(3))[..., None]
        rgb = crumb + (crust - crumb) * rim[..., None]
        store(0, 1024 * side, rgb + (cells * (1 - 0.65 * rim) + 8 * field(0))[..., None])

    size = (256, 1024)
    roast = 12 * field((12, 32), size) + 8 * field(3, size) + 9 * field(0.6, size)
    roast += 14 * np.cos(np.linspace(-np.pi, np.pi, 256))[:, None]
    store(1024, 0, [160, 78, 28] + roast[..., None])
    grain = field((2, 46), size) * 7 + field((0.22, 9), size) * 10 + field(0, size) * 3
    store(1280, 0, np.array([189, 195, 199]) + grain[..., None])

    # Oiled hardwood with through pins, a narrow ferrule and end binding.
    u, v = x[:512] * 146, y[:512] * 2 + 0.5
    band = 19 * v + 0.4 * np.sin(0.08 * u + 6 * v) + 0.35 * field((14, 48), u.shape)
    grain = 9 * np.sin(band * 2.1) + 8 * np.cos(9 * band) + 6 * field((0.5, 18), u.shape)
    grain += 5 * field(0, u.shape) - 12 * np.maximum(np.sin(band * 4.2), 0) ** 12
    wood = [126, 67, 35] + grain[..., None] * [1, 0.76, 0.48]
    for pin in (-51, 42):
        r = np.hypot(u - pin, 10 * np.cos(np.pi * v))
        wood[r < 2.65] = [60, 34, 16]
        wood[r < 2.2] = [195, 159, 101]
    wood[(u < -64) | (u > 57)] = [51, 47, 43]
    wood[(np.abs(u + 63) < 0.6) | (np.abs(u - 56) < 0.6)] = [212, 163, 89]
    store(1536, 0, wood)
    r = np.hypot(x, y) * 246
    glaze = [231, 225, 209] + 1.7 * field(0)[..., None]
    glaze[(abs(r - 115) < 1.5) | (abs(r - 105) < 0.55)] = [42, 99, 104]
    glaze[abs(r - 112) < 0.42] = [178, 134, 71]
    store(1024, 1024, glaze)
    Image.fromarray(atlas[::-1]).save(ROOT / "textures" / (TASK + ".png"))


def finish(stage, name, roughness, metallic=0.0):
    path = "/World/materials/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    reader = UsdShade.Shader.Define(stage, path + "/uv")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/color")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"../textures/{TASK}.png"))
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
    return mat


def unwrap(stage, name, mesh, parts):
    tri = np.vstack([p[f] for p, f in parts])
    x, y, z = tri.transpose(2, 0, 1)
    normals = trimesh.triangles.normals(tri)[0]
    n = np.repeat(normals[:, None], 3, axis=1)
    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    if name == "bread":
        u = 0.25 + x / 216 + 0.5 * (z.mean(1)[:, None] < 0)
        v = 0.25 + y / 216
        wall = np.abs(normals[:, 2]) < 0.1
        # Project the near-vertical crust separately from the two cut sides.
        u[wall] = 0.25 + np.where(abs(normals[wall, 0:1]) > 0.7, y[wall], x[wall]) / 220
        v[wall] = 0.5625 + z[wall] / 128
        binding.Bind(finish(stage, "toast", 0.88))
    elif name == "plate":
        u, v = 0.75 + x / 492, 0.75 + y / 492
        binding.Bind(finish(stage, "glaze", 0.23))
    else:
        u, v = 0.25 + (x - 115) / 244, 0.6875 + y / 600
        wood = x.max(1) <= 59
        u[wood] = 0.25 + x[wood] / 292
        v[wood] = 0.875 + 0.119 * np.sin(np.arctan2(y[wood], z[wood]))
        grip = (x.max(1) <= 66) & (abs(normals[:, 0]) < 0.95)
        n[grip, :, 1:] = (
            tri[grip, :, 1:]
            * np.sqrt(1 - normals[grip, 0:1, None] ** 2)
            / np.linalg.norm(tri[grip, :, 1:], axis=2, keepdims=True)
        )
        binding.Bind(finish(stage, "steel", 0.31, 0.83))
        subset = binding.CreateMaterialBindSubset("grip", np.flatnonzero(wood).tolist())
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(finish(stage, "walnut", 0.49))
    mesh.CreateNormalsAttr(n.reshape(-1, 3).astype("f"))
    mesh.SetNormalsInterpolation("faceVarying")
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    st.Set(np.column_stack((u.ravel(), v.ravel())).astype("f"))


def scene():
    path = ROOT / "scenes" / f"{TASK}.usda"
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    for view, eye, look, f in [
        ("Detail", [-0.18, 1.32, 1.56], [0.0, 0.56, 0.87], 30.0),
        ("InHand", [-0.18, 1.32, 1.56], [-0.04, 0.50, 0.96], 25.5),
        ("FlipDetail", [0.0, 0.96, 1.24], [0.0, 0.58, 0.85], 34.0),
        ("Side", [0.56, 0.72, 1.138], [0.0, 0.560, 0.925], 31.0),
        ("Turn", [0.56, 1.22, 1.42], [0.0, 0.605, 0.951], 28.0),
        ("Profile", [0.73, 0.90, 1.28], [0.0, 0.605, 0.946], 26.0),
        ("Overview", [0.46, 1.78, 1.72], [0.0, 0.45, 1.055], 21.0),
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
                "position": Gf.Vec3d(-0.22, 1.38, 1.62),
                "target": Gf.Vec3d(0.0, 0.56, 0.87),
            },
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(root)
    out.GetPrimAtPath("/World").referenceList.explicitItems = [
        Sdf.Reference("../models/studio.usdc"),
        Sdf.Reference(f"../models/{TASK}.usdc"),
    ]
    path.write_text(out.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    paint_atlas()
    build(True)
    build(False)
    scene()
