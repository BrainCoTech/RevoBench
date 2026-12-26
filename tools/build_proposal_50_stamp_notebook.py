"""Convert the original scans and print two registration marks on the cover UV atlas."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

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


def register(image, points, faces, uv):
    # Rasterize the inverse UV map, so a line has the same width on either
    # side of an atlas seam. Ink is confined to the original top triangles.
    rgb = np.array(image)
    pixels = (uv * [1, -1] + [0, 1]) * image.size - 0.5
    for face in faces[points[faces, 2].min(1) > COVER - 0.4]:
        triangle = pixels[face]
        a, b = triangle[1:] - triangle[0]
        det = a[0] * b[1] - a[1] * b[0]
        if abs(det) < 1e-8:
            continue
        x0, y0 = np.floor(triangle.min(0)).astype(int)
        x1, y1 = np.ceil(triangle.max(0)).astype(int)
        y, x = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        dx, dy = x - triangle[0, 0], y - triangle[0, 1]
        u = (dx * b[1] - dy * b[0]) / det
        v = (dy * a[0] - dx * a[1]) / det
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        u, v = u[inside], v[inside]
        xy = np.column_stack([1 - u - v, u, v]) @ points[face, :2]
        for i, target in enumerate(TARGETS):
            s, t = np.abs(xy - target).T
            edge = np.maximum(s, t)
            cross = (np.minimum(s, t) < 0.85) & (edge < 7)
            outline = (np.abs(edge - 34) < 0.8) | (
                (np.abs(edge - 34) < 1.45) & (np.minimum(s, t) > 25)
            )
            # One or two short register bars denote the order.
            bars = (np.abs(xy[:, 1] - 40) < 0.95) & ((s < 4) if i == 0 else (np.abs(s - 5) < 3.5))
            ink = cross | outline | bars
            rgb[y[inside][ink], x[inside][ink]] = [226, 190, 126]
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
        image = register(image, points, faces, uv)
    else:
        face = points[points[:, 2] < 0.5, :2]
        points[:, :2] -= (face.max(0) + face.min(0)) / 2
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
            st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            )
            st.Set(Vt.Vec2fArray.FromNumpy(np.array(uv, dtype="f")))
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(surface(stage, name))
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
    eye = Gf.Vec3d(-0.135, 0.931, 1.255)
    focus = Gf.Vec3d(0.14, 0.48, 0.921)
    for name, position, target, focal in [
        ("Overview", (-0.52, 1.75, 1.79), (0.06, 0.4, 1.08), 22),
        ("Detail", eye, focus, 24),
        ("Profile", (0.05, 1.09, 0.99), (0.12, 0.49, 0.914), 32),
        ("Contact", (-0.087, 0.76, 0.962), (0.089, 0.494, 0.889), 32),
        ("Grip", (0.54, 0.775, 1.153), (0.23, 0.47, 0.932), 25),
        ("Cover", (0.24, 0.63, 1.50), (0.133, 0.48, 0.862), 34),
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
    build(items, True)
    build(items, False)
    scene()
