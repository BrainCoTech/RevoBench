"""Convert the original scans and register a directional die and a lay-flat spread."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_common import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

from revobench.tabletop.stamp_ink import PAGE_MM, PAGE_SIZE, PX, RADIUS, die, pixels
from revobench.tabletop.verify_stamp import (
    BASIS,
    BODIES,
    COVER,
    FRICTION,
    MASSES,
    MODELS,
    ORIGIN,
    START,
    TARGETS,
    TASK,
    YAW,
)

ROOT = MODELS.parent
# Uniform mm per glTF unit. The loose bookmark extends beyond the hardcover.
SCANS = {
    "stamp": (
        "203_seal/base6.glb",
        50.0,
        "b2964d17f4ae8c4252a586309b4870e9b0ab302eade19f6c8989a6161fd418a7",
    ),
    "notebook": (
        "196_notebook/base2.glb",
        135.0,
        "8c3c3fd230faa46a8812c4c39a78cbc7b39c2d746d0c41b49944e6d28a8ab06d",
    ),
}


def paper():
    """Two blank register boxes, read from the operator's side of the table."""
    sheet = Image.new("RGB", PAGE_SIZE, (244, 239, 222))
    draw = ImageDraw.Draw(sheet)
    line = (143, 166, 172)
    navy = (31, 68, 87)
    for number, center in enumerate(TARGETS, 1):
        def p(dx, dy):
            return tuple(pixels(center) + np.array([dx, dy]) * PX)

        for y in (-57, -50, 44, 52, 60):
            draw.line([p(-34, y), p(34, y)], line, width=2)
        draw.text(
            p(-34, -64), f"{number:02}", fill=navy, anchor="lm",
            font=ImageFont.load_default(size=7 * PX), stroke_width=1,
        )
        draw.line([p(-21, -64), p(34, -64)], navy, width=3)
        draw.rectangle([p(-34, -34), p(34, 34)], outline=navy, width=PX)
        for i in (-1, 1):
            for j in (-1, 1):
                draw.line(
                    [p(25 * i, 34 * j), p(34 * i, 34 * j), p(34 * i, 25 * j)],
                    navy, width=2 * PX, joint="curve",
                )
        draw.polygon([p(0, -46), p(-5, -40), p(5, -40)], navy)
        draw.line([p(0, -41), p(0, -37)], navy, width=2 * PX)
    # Page edges, paper grain and a central sewn gutter. The two writing
    # areas remain coplanar with the top triangles of the original scan.
    draw.rounded_rectangle([pixels([97, -72]).tolist(), pixels([-97, 72]).tolist()],
                           radius=3 * PX, outline=(191, 177, 149), width=3)
    x = np.abs(np.arange(PAGE_SIZE[0]) - PAGE_SIZE[0] / 2 + 0.5) / PX
    shade = 1 - 0.26 * np.exp(-x / 3) - 0.36 * np.exp(-x / 0.35)
    grain = np.random.default_rng(0).normal(0, 2, (*PAGE_SIZE[::-1], 1))
    rgb = np.asarray(sheet) * shade[:, None] + grain
    return Image.fromarray(rgb.clip(0, 255).astype("uint8"))


def register(image, points, faces, uv):
    # Invert the original atlas per triangle so the index crosses UV seams.
    rgb = np.array(image)
    art = np.asarray(die())
    pixels = (uv * [1, -1] + [0, 1]) * image.size - 0.5
    for face in faces:
        triangle = pixels[face]
        a, b = triangle[1:] - triangle[0]
        det = a[0] * b[1] - a[1] * b[0]
        if abs(det) < 1e-8:
            continue
        x0, y0 = np.maximum(0, np.floor(triangle.min(0)).astype(int))
        x1, y1 = np.minimum(np.array(image.size) - 1, np.ceil(triangle.max(0)).astype(int))
        y, x = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        dx, dy = x - triangle[0, 0], y - triangle[0, 1]
        u = (dx * b[1] - dy * b[0]) / det
        v = (dy * a[0] - dx * a[1]) / det
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        u, v = u[inside], v[inside]
        sx, sy, z = (np.column_stack([1 - u - v, u, v]) @ points[face]).T
        colors = rgb[y[inside], x[inside]]
        # Face down on the paper, the printed artwork reads upright. Looking
        # directly at the underside, its letters are naturally mirrored.
        sole = z < 0.1
        col = ((RADIUS - sx[sole]) * 2 * PX).astype(int)
        row = ((RADIUS + sy[sole]) * 2 * PX).astype(int)
        colors[sole] = np.where(art[row, col, None] > 127, [224, 87, 83], [66, 25, 35])
        colors[(z >= 0.1) & (z < 3)] = [74, 29, 38]
        # A dark enamel index on the knob and cylindrical skirt, with arrows
        # visible both from above and from the front while the hand is closed.
        s = np.abs(sx)
        stripe = (s < 1.6) & (sy > 0) & (z > 4) & (z < 89)
        front = (sy > 23) & (z > 17) & (s < 24 - z)
        cap = (z > 89) & (((sy > -5) & (s < 1.6)) | ((sy < -4) & (s < sy + 11)))
        colors[stripe | front | cap] = [27, 50, 65]
        rgb[y[inside], x[inside]] = colors
    return Image.fromarray(rgb)


def scan(folder, name):
    file, scale, digest = SCANS[name]
    path = folder / file
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected scan for {name}")
    model = trimesh.load(path, process=False).to_geometry()
    points = model.vertices[:, [0, 2, 1]] * [1, -1, 1] * scale
    points[:, 2] -= points[:, 2].min()
    image = model.visual.material.baseColorTexture
    faces, uv = model.faces, model.visual.uv
    if name == "notebook":
        cover = points[points[:, 2] > COVER - 0.2, :2]
        points[:, :2] -= (cover.max(0) + cover.min(0)) / 2
    else:
        face = points[points[:, 2] < 0.5, :2]
        points[:, :2] -= (face.max(0) + face.min(0)) / 2
        image = register(image, points, faces, uv)
    print(name, points.min(0), points.max(0))
    image.save(ROOT / "textures" / f"{TASK}_{name}.png")
    return points, faces, uv


def surface(stage, name):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Color")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(f"../textures/{TASK}_{name}.png")
    )
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def colliders(stage, path, name, points, faces, material):
    # Cook disjoint triangle groups from the scan. Splitting at the neck
    # preserves its concavity. Keep the ribbon out of the book's support hull.
    center = points[faces].mean(1)
    if name == "stamp":
        group = np.searchsorted([29.6, 38, 48, 56, 67], center[:, 2])
    else:
        group = (center[:, 0] < -102.0).astype(int)
    for i in np.unique(group):
        ids, indices = np.unique(faces[group == i].ravel(), return_inverse=True)
        prim = mesh(stage, f"{path}/scan_{i}", points[ids], indices.reshape(-1, 3))
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        physx(prim, "Collision", "contactOffset", 0.00025)
        physx(prim, "Collision", "restOffset", 0.0)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def build(items, physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    base = ("" if physical else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for i, name in enumerate(BODIES):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        origin = Gf.Vec3d(*(ORIGIN + BASIS @ START[i] * 0.001))
        points, faces, uv = items[name]
        if physical:
            obj.AddTranslateOp().Set(origin)
            angle = np.deg2rad(YAW / 2)
            obj.AddOrientOp().Set(Gf.Quatf(float(np.cos(angle)), 0, 0, float(np.sin(angle))))
            body = obj.GetPrim()
            rb = UsdPhysics.RigidBodyAPI.Apply(body)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(body).CreateMassAttr(MASSES[i])
            physx(body, "RigidBody", "sleepThreshold", 0.0)
            physx(body, "ContactReport", "threshold", 0.0)
            material = physics_material(stage, "/" + name.title(), *FRICTION[i])
            colliders(stage, path, name, points, faces, material)
        else:
            matrix = Gf.Matrix4d(1).SetRotate(Gf.Matrix3d(BASIS.T.tolist()))
            obj.AddTransformOp().Set(matrix.SetTranslateOnly(origin))
            prim = mesh(stage, path + "/scan", points, faces)
            binding = UsdShade.MaterialBindingAPI.Apply(prim)
            binding.Bind(surface(stage, name))
            interpolation = "vertex"
            if name == "notebook":
                # Reuse the scan's actual top faces, with a planar paper UV.
                # Face-varying UVs preserve the edge, binding and ribbon atlas.
                top = points[faces, 2].min(1) > COVER - 0.4
                subset = binding.CreateMaterialBindSubset("paper", np.flatnonzero(top).tolist())
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(surface(stage, "page"))
                coords = uv[faces].copy()
                coords[top] = 0.5 - points[faces[top], :2] / PAGE_MM
                uv = coords.reshape(-1, 2)
                interpolation = "faceVarying"
            st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, interpolation
            )
            st.Set(Vt.Vec2fArray.FromNumpy(np.array(uv, dtype="f")))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    if physical:
        out.GetPrimAtPath("/Table").referenceList.explicitItems = [
            Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
        ]
    out.Export(str(MODELS / (TASK + ("_physics" if physical else "") + ".usdc")))


def scene():
    stage = layer()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    eye = Gf.Vec3d(0.22, 0.886, 1.411)
    focus = Gf.Vec3d(0.14, 0.49, 0.906)
    for name, position, target, focal in [
        ("Overview", (-0.52, 1.75, 1.79), (0.06, 0.4, 1.08), 22),
        ("Detail", eye, focus, 32),
        ("Profile", (0.05, 1.09, 0.99), (0.12, 0.49, 0.914), 32),
        ("Contact", (-0.087, 0.76, 0.962), (0.089, 0.494, 0.889), 32),
        ("Grip", (0.54, 0.775, 1.153), (0.23, 0.47, 0.932), 25),
        ("Cover", (0.24, 0.63, 1.50), (0.133, 0.48, 0.862), 34),
        ("Page", (0.11, 0.604, 1.32), (0.092, 0.499, 0.845), 42),
        ("Sole", (0.26, 0.502, 0.829), (0.255, 0.47, 0.89), 17),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + name)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        cam.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {"position": eye, "target": focus},
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(root)
    out.GetPrimAtPath("/World").referenceList.explicitItems = [
        Sdf.Reference("../models/studio.usdc"),
        Sdf.Reference(f"../models/{TASK}.usdc"),
    ]
    (ROOT / "scenes" / f"{TASK}.usda").write_text(
        out.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", type=Path)
    folder = parser.parse_args().objects
    items = {name: scan(folder, name) for name in BODIES}
    paper().save(ROOT / "textures" / f"{TASK}_page.png")
    build(items, True)
    build(items, False)
    scene()
