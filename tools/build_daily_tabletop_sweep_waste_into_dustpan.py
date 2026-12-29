"""Build the five free sweep bodies. All convex pieces use mm in the design frame."""

from itertools import pairwise, product
from pathlib import Path

import numpy as np
from build_common import layer, physx
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull, Delaunay

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
M = ROOT / "models"
TASK = "daily_tabletop_sweep_waste_into_dustpan"
ORIGIN = np.array([0.0, 0.60, 0.8225])
# Diffuse reflectance and perceptual roughness of each finish.
FINISH = {
    "spruce": ((0.025, 0.195, 0.184), 0.56),
    "rim": ((0.062, 0.32, 0.285), 0.46),
    "rubber": ((0.017, 0.033, 0.039), 0.74),
    "oak": ((0.51, 0.25, 0.085), 0.51),
    "nylon": ((0.035, 0.086, 0.082), 0.71),
    "paper": ((0.86, 0.78, 0.63), 0.88),
}
# Rolled sheets of 80 g/m² stock, roughly 90 x 125, 100 x 150 and 80 x 125 mm.
PAPER_KG = (0.0009, 0.0012, 0.0008)


def artwork():
    rng = np.random.default_rng(480)
    y, x = np.mgrid[0:512, 0:1024]
    # Saw-cut grain, latewood bands and pores. Both grips use the same stock.
    grain = y + 7 * np.sin(x * 0.011 + y / 93) + 1.7 * np.sin(x / 38 + y / 19)
    rings = np.sin(grain * 0.28 + 2.1 * np.cos(grain / 27))
    oak = 1 - 0.14 * rings**8 + 0.055 * rings + 0.032 * np.sin(grain * 2)
    oak += rng.normal(0, 0.026, y.shape)
    oak = oak[..., None] * [192, 135, 83]
    # Packed nylon with irregular polished ends and a darker ferrule shadow.
    t = y / 511
    strand = rng.uniform(0.6, 1.4, 1024)
    fibres = (0.68 + 0.32 * np.minimum(1, t * 5)) * strand
    fibres += 0.6 * np.clip((t - rng.uniform(0.7, 0.94, 1024)) * 6, 0, 1)
    nylon = fibres[..., None] * [54, 89, 84]
    # A different irregular network of compressed ridges for each paper.
    papers = []
    for tint in ([234, 218, 190], [245, 237, 220], [213, 183, 143]):
        sites = rng.uniform((-90, -90), (1114, 602), (440, 2))
        tri = Delaunay(sites)
        xy = np.stack((x, y), axis=-1).astype(float)
        for scale, strength in [(13, 120), (3, 9)]:
            xy += gaussian_filter(rng.normal(size=xy.shape), (scale, scale, 0)) * strength
        ids = tri.find_simplex(xy)
        mat = tri.transform[ids]
        uv = np.einsum("...ij,...j->...i", mat[..., :2, :], xy - mat[..., 2, :])
        edge = np.minimum(uv.min(-1), 1 - uv.sum(-1))
        shade = rng.uniform(0.83, 1.05, len(tri.simplices))[ids]
        shade -= np.exp(-abs(edge) * 12) * rng.uniform(-0.18, 0.48, len(tri.simplices))[ids]
        shade += 0.06 * np.sin(uv[..., 0] * 7) * np.sin(uv[..., 1] * 2)
        shade += rng.normal(0, 0.018, x.shape)
        papers.append(shade[..., None] * tint)
    mould = rng.normal(0, 3.2, y.shape)[..., None] + [44, 122, 119]
    atlas = np.vstack([oak, nylon, *papers, mould]).clip(0, 255)
    Image.fromarray(atlas.astype("uint8")).save(ROOT / "textures/sweep_surfaces.png")


def materials(stage):
    for key, (color, roughness) in FINISH.items():
        path = "/World/Looks/Sweep_" + key
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        t = Sdf.ValueTypeNames
        rgb = shader.CreateInput("diffuseColor", t.Color3f)
        rgb.Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", t.Float).Set(roughness)
        if key in ("oak", "nylon", "paper", "spruce"):
            reader = UsdShade.Shader.Define(stage, path + "/UV")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", t.String).Set("st")
            texture = UsdShade.Shader.Define(stage, path + "/Grain")
            texture.CreateIdAttr("UsdUVTexture")
            texture.CreateInput("file", t.Asset).Set(
                Sdf.AssetPath("../textures/sweep_surfaces.png")
            )
            texture.CreateInput("sourceColorSpace", t.Token).Set("sRGB")
            texture.CreateInput("st", t.Float2).ConnectToSource(
                reader.CreateOutput("result", t.Float2)
            )
            rgb.ConnectToSource(texture.CreateOutput("rgb", t.Float3))
        mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", t.Token))


def box(x, y, z):
    return np.array(list(product(x, y, z)), float)


def rounded(cx, cy, w, d, r, z, n=4):
    return np.array(
        [
            (cx + i * (w / 2 - r + r * np.cos(a)), cy + j * (d / 2 - r + r * np.sin(a)), z)
            for i, j in product([-1, 1], repeat=2)
            for a in np.linspace(0, np.pi / 2, n)
        ]
    )


def ring(x, width, height, z, n=24):
    a = (np.arange(n) + 0.5) * (2 * np.pi / n)
    return np.column_stack((np.full_like(a, x), width * np.cos(a), z + height * np.sin(a)))


def socket(sign):
    profile = [
        (0, 30, 18, 24),
        (3, 23, 15.6, 26),
        (7, 16, 12.8, 29),
        (11, 12.6, 11.5, 30.5),
        (14, 11, 11, 31.5),
        (16, 10, 10, 32),
    ]
    if sign > 0:
        profile = [(0, 24, 6, 35), (2, 18, 7.5, 34.5), (4, 13, 9, 33), (6, 10, 10, 32)]
    return np.asarray(profile, float)


def grip(root, sign):
    """Elliptical moulded socket blending into an oiled, 20 mm turned grip."""
    profile = socket(sign)
    for i, (a, b) in enumerate(pairwise(profile)):
        p = np.vstack([ring(root + sign * d, w, h, z) for d, w, h, z in (a, b)])
        yield f"socket_{i}", p, "spruce" if i < 4 else "rubber"
    yield (
        "handle",
        np.vstack(
            [
                ring(root + sign * d, r, r, 32, 20)
                for d, r in [(profile[-1][0], 10), (126, 10), (130, 8.7), (132, 4)]
            ]
        ),
        "oak",
    )


def scoop():
    yield "floor", box((-112, -21), (-74, 74), (0, 2)), "spruce"
    # 21 mm squeegee runs flush to the floor and thins to 80 microns at the desk.
    yield (
        "lip",
        np.array([(x, y, z) for x, h in [(-21, 2), (0, 0.08)] for y in [-74, 74] for z in [0, h]]),
        "rubber",
    )
    yield (
        "back",
        np.vstack(
            [
                rounded(-114, 0, 4, 148, 1.6, 0),
                rounded(-114, 0, 4, 148, 1.6, 41.8),
                rounded(-114, 0, 2, 146, 0.6, 43),
            ]
        ),
        "spruce",
    )
    yield from grip(-116, -1)
    for i, sign in enumerate([-1, 1]):
        # Rolled, bevelled upper edges and a web in the back of each sidewall.
        heights = [(-112, 43), (-89, 42), (-72, 40), (-57, 36), (-44, 30), (-3, 4)]
        sections = []
        for x, h in heights:
            foot = 2 if x <= -21 else 2 + (x + 21) * (0.08 - 2) / 21
            sections.extend(
                (x, sign * y, dz)
                for y, dz in [(71, foot), (74, foot), (74, h - 1), (73, h), (72, h), (71, h - 1)]
            )
        yield f"rail{i}", np.array(sections), "spruce"
        for j, ((x, h), (u, k)) in enumerate(pairwise(heights)):
            yield (
                f"bead_{i}_{j}",
                np.array(
                    [
                        (a, sign * y, b + z)
                        for a, b in [(x, h), (u, k)]
                        for y, z in [(71, -1), (74, -1), (74, 0), (73.4, 0.6), (71.6, 0.6), (71, 0)]
                    ]
                ),
                "rim",
            )
        for j, y in enumerate((42, 62)):
            yield (
                f"rib_{i}_{j}",
                np.array(
                    [
                        (x, sign * (y + dy), z)
                        for x, z in [(-112, 2), (-112, 37), (-104, 2)]
                        for dy in [-1, 1]
                    ]
                ),
                "spruce",
            )


def brush():
    yield from grip(54, 1)
    yield (
        "cap",
        np.vstack(
            [
                rounded(27, 0, w, d, r, z, 4)
                for z, w, d, r in [
                    (27, 52, 92, 8),
                    (29, 54, 94, 9),
                    (41, 54, 94, 9),
                    (44, 48, 88, 6),
                ]
            ]
        ),
        "oak",
    )
    yield "ferrule", np.vstack([rounded(27, 0, 54, 92, 6, z) for z in (25, 27)]), "spruce"
    # Tufts fan out into a densely packed, flat-cut bed at the last 4 mm.
    # Model the contiguous tips once, without overlapping contact faces.
    yield "bristles", box((0, 54), (-44, 44), (0, 4)), "nylon"
    for i, j in product(range(6), range(11)):
        x, y = 4.5 + 9 * i, 8 * (j - 5)
        yield (
            f"bristles_{i}_{j}",
            np.vstack(
                [
                    rounded(x, y, 9, 8, 0.6, 4, 3),
                    rounded(x, y, 9, 7.6, 1.1, 15, 3),
                    rounded(x, y, 7.5, 6.7, 1.6, 25, 3),
                ]
            ),
            "nylon",
        )


def paper(index):
    """Skew, squash and fold each sheet around its own irregular perimeter."""
    rng = np.random.default_rng(320 + index)
    rx, ry, bottom, top = [(11, 11, 7.6, 10.5), (12.8, 11.3, 8, 11.7), (10.4, 9.8, 7, 8.4)][index]
    n = (10, 13, 8)[index]
    a = np.arange(n) * 2 * np.pi / n
    skew = (0.20, -0.14, 0.29)[index]
    vertices = []
    for z, r in [(-bottom, 0.66), (-4, 0.93), (1, 1), (5.5, 0.88), (top, 0.48)]:
        t = a + rng.uniform(-0.19, 0.19, n)
        s = r * rng.uniform(0.89, 1.075, n)
        h = np.maximum(z + rng.uniform(-1.8, 1.8, n), -bottom) if z > -bottom else np.full(n, z)
        vertices.extend(np.column_stack((rx * s * np.cos(t) + skew * h, ry * s * np.sin(t), h)))
    vertices = np.array(vertices)
    pieces = [("paper", vertices, "paper")]
    # A folded flap is another solid on the sheet, sharing its entire
    # triangular base with the core. Creases stand proud of the bearing hull.
    hull = ConvexHull(vertices)
    for face, plane in zip(hull.simplices, hull.equations, strict=True):
        a, b, c = vertices[face]
        if plane[2] < 0.4 or min(a[2], b[2], c[2]) < 1:
            continue
        if np.linalg.norm(np.cross(b - a, c - a)) < 7:
            continue
        peak = rng.uniform(0.8, 2.6) * plane[:3]
        fold = np.array(
            [a, b, c, 0.8 * a + 0.1 * b + 0.1 * c + peak, 0.1 * a + 0.6 * b + 0.3 * c + 0.6 * peak]
        )
        pieces.append((f"crease_{len(pieces)}", fold, "paper"))
    return pieces, 0.25 + bottom


def parts():
    yield "dustpan", (0, -85, 0.25), 0.110, scoop()
    yield "brush", (92, -85, 0.25), 0.080, brush()
    for i, (x, y) in enumerate([(43, -31), (53, 0), (37, 31)]):
        pieces, z = paper(i)
        yield f"waste_{i + 1}", (x, y - 85, z), PAPER_KG[i], pieces


def finish(mesh, v, faces, normal, name, part, key):
    mesh.CreateDisplayColorAttr([FINISH[key][0]])
    mat = UsdShade.Material.Get(mesh.GetPrim().GetStage(), "/World/Looks/Sweep_" + key)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    x, y, z = v[faces.ravel()].T
    if part.startswith("socket"):
        # Interpolate the longitudinal tangent over adjacent frusta to keep
        # specular highlights continuous across the separate convex pieces.
        root, sign = (-116, -1) if name == "dustpan" else (54, 1)
        profile = socket(sign)
        idx = abs((x - root)[:, None] * sign - profile[:, 0]).argmin(1)
        _, w, h, cz = profile[idx].T
        dx, dw, dh, dz = np.gradient(profile, axis=0)[idx].T
        u = y / w
        t = (z - cz) / h
        nx = -(u * u * dw / w + t * (t * dh + dz) / h) / (dx * sign)
        normals = np.column_stack((nx, u / w, t / h))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        caps = np.repeat(abs(normal[:, 0]) > 0.99999, 3)
        normals[caps] = normal.repeat(3, axis=0)[caps]
        mesh.CreateNormalsAttr(normals.astype("f"))
        mesh.SetNormalsInterpolation("faceVarying")
    if part == "handle":
        # Keep the shoulders sharp while interpolating around the turned grip.
        normals = normal.repeat(3, axis=0)
        angle = np.arctan2(normals[:, 2], normals[:, 1])
        theta = np.arctan2(z - 32, y)
        mask = (np.cos(angle - theta) > 0.96) & (abs(normals[:, 0]) < 0.99)
        normals[mask, 1:] = np.column_stack((np.cos(theta[mask]), np.sin(theta[mask]))) * (
            np.linalg.norm(normals[mask, 1:], axis=1, keepdims=True)
        )
        mesh.CreateNormalsAttr(normals.astype("f"))
        mesh.SetNormalsInterpolation("faceVarying")

    if key == "oak":
        tile = 0
        u = (x - x.min()) / np.ptp(x)
        w = 0.5 + (0.76 * y + 0.23 * (z - 32)) / np.ptp(y)
        if part == "cap":
            u, w = 0.5 + y / 98, 0.5 + (x - 27 + (z - 36) * 0.17) / 60
    elif key == "nylon":
        tile = 1
        u = (x + y + 44) / 194
        w = z / 25
    elif key == "spruce":
        tile = 5
        u = (x + 150 + 0.7 * z) / 252
        w = (y + 74 + 0.4 * z) / 172
    elif key == "paper":
        tile = 1 + int(name[-1])
        # Project onto the dominant plane of each real facet.
        coords = np.stack((x, y, z), axis=0)
        axis = abs(normal).argmax(axis=1).repeat(3)
        idx = np.arange(len(x))
        u = 0.5 + coords[(axis + 1) % 3, idx] / 62
        w = 0.5 + coords[(axis + 2) % 3, idx] / 32
    else:
        return
    uv = np.column_stack((0.01 + 0.98 * u, 1 - (tile + 0.99 - 0.98 * w) / 6))
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set(uv.astype("f"))


def build(physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(M / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        material = UsdShade.Material.Define(stage, "/Surface")
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(0.95)
        api.CreateDynamicFrictionAttr(0.85)
        api.CreateRestitutionAttr(0.0)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        materials(stage)
    for name, pos, mass, pieces in parts():
        path = ("/" if physical else "/World/Objects/") + name
        body = UsdGeom.Xform.Define(stage, path)
        body.AddTransformOp().Set(
            Gf.Matrix4d().SetTranslate(Gf.Vec3d(*(ORIGIN + np.array(pos) * 0.001)))
        )
        if physical:
            p = body.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(p).CreateKinematicEnabledAttr(False)
            p.CreateAttribute(
                "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, custom=False
            ).Set(False)
            UsdPhysics.MassAPI.Apply(p).CreateMassAttr(mass)
            physx(p, "RigidBody", "sleepThreshold", 0.0)
            physx(p, "ContactReport", "threshold", 0.0)
        for part, v, key in pieces:
            hull = ConvexHull(v)
            faces = hull.simplices.copy()
            a, b, c = v[faces].transpose(1, 0, 2)
            flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
            faces[flip] = faces[flip, ::-1]
            v = v[hull.vertices]
            faces = np.searchsorted(hull.vertices, faces)
            mesh = UsdGeom.Mesh.Define(stage, path + "/" + part)
            mesh.CreatePointsAttr((v * 0.001).astype(np.float32))
            mesh.CreateFaceVertexCountsAttr([3] * len(faces))
            mesh.CreateFaceVertexIndicesAttr(faces.ravel())
            mesh.CreateSubdivisionSchemeAttr("none")
            p = mesh.GetPrim()
            if physical:
                UsdPhysics.CollisionAPI.Apply(p)
                UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
                physx(p, "Collision", "contactOffset", 0.00025)
                physx(p, "Collision", "restOffset", 0.0)
                UsdShade.MaterialBindingAPI.Apply(p).Bind(material, materialPurpose="physics")
                if name == "dustpan":
                    # Hollow grip and solid moulded scoop.
                    UsdPhysics.MassAPI.Apply(p).CreateDensityAttr(
                        350.0 if part == "handle" else 1050.0
                    )
            else:
                finish(mesh, v, faces, hull.equations[:, :3], name, part, key)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    if physical:
        out.GetPrimAtPath("/Table").referenceList.explicitItems = [
            Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
        ]
    path = M / (TASK + ("_physics" if physical else "") + ".usdc")
    # Crate tables may be reordered even when geometry is unchanged.
    existing = Sdf.Layer.FindOrOpen(str(path)) if path.exists() else None
    if existing and existing.ExportToString() == out.ExportToString():
        return
    if not out.Export(str(path)):
        raise OSError(f"Cannot write {path}")


def scene():
    path = ROOT / "scenes" / (TASK + ".usda")
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    for view, eye, look, f in [
        ("Detail", [-0.12, 1.12, 1.50], [-0.005, 0.54, 0.89], 29.0),
        ("PanDetail", [-0.17, 0.83, 1.24], [-0.075, 0.515, 0.88], 27.0),
        ("BrushDetail", [0.10, 0.79, 1.19], [0.135, 0.515, 0.89], 26.0),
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
    artwork()
    build(True)
    build(False)
    scene()
