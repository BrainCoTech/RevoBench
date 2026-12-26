"""Build the scanned skillet, lemon and stone coaster for a two-handed carry."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

from revobench.tabletop.verify_skillet import (
    BODIES,
    DESK,
    FLOOR,
    FRUIT,
    GRIP,
    MASSES,
    MODELS,
    START,
    STONE,
    TASK,
    YAW,
)

ROOT = MODELS.parent
SCANS = {
    "skillet": (
        "027-a_skillet/google_16k/textured.obj",
        "8e0dfe62b3d96f8f7ce46b26426170f0a7de3f3aa0387de41ebfd78767d924a6",
    ),
    "lemon": (
        "014_lemon/textured.obj",
        "75612e60a41fb3d5339d6feb1c0826f515b67ad5a35bd84c5dd6276cb22a969a",
    ),
    "coaster": (
        "137_coaster/base0.glb",
        "982bb9441fa9296c183b952004069161a833a5031ec67e3229114dc430b4a382",
    ),
}


def scan(folder, name):
    source, digest = SCANS[name]
    path = folder / source
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected scan for {name}")
    model = trimesh.load(path, process=False)
    if name == "coaster":
        model = model.to_geometry()
        model.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        image = model.visual.material.baseColorTexture
    else:
        image = model.visual.material.image
    points = (model.vertices - model.bounds.mean(0)) * 1000
    if name == "coaster":
        points *= 160 / np.ptp(points, axis=0).max()
        points[:, 2] -= points[:, 2].min()
    elif name == "skillet":
        # Centre on the rim fit. The raw reconstruction has spurious lobes
        # extending 51 mm BELOW the stove plane. Project just those vertices
        # onto that plane, preserving the open sector opposite the handle.
        points = model.vertices * 1000 + [132, -19.4, 0]
        points[:, 2] = np.maximum(0, points[:, 2])
    model.vertices = points
    image.convert("RGB").save(ROOT / "textures" / f"{TASK}_{name}.jpg", quality=94, subsampling=0)
    faces = model.faces
    center = points[faces].mean(axis=1)
    if name == "skillet":
        x, y, z = center.T
        radius = np.hypot(x, y)
        # Split the heel and upright wall at each azimuth. Do not cap the
        # cooking surface, the scan's missing wall or the handle eye.
        sector = np.floor((np.arctan2(y, x) % (2 * np.pi)) * 36 / (2 * np.pi)).astype(int)
        group = np.where(radius < 111, 0, 1 + sector + 36 * (z > 5.5))
        handle = (x > 137) & (abs(y) < 32)
        group[handle] = 100 + np.searchsorted([170, 199, 226, 253, 280, 300, 315, 328], x[handle])
        group[(x > 298) & (y < -7)] += 10
        points = (
            points @ trimesh.transformations.rotation_matrix(np.radians(YAW), [0, 0, 1])[:3, :3].T
        )
        model.vertices = points
    elif name == "lemon":
        group = np.argmax(np.column_stack((center, -center)), axis=1)
    else:
        group = np.zeros(len(faces), int)
    print(name, len(faces), np.ptp(points, axis=0), points.min(0), len(np.unique(group)))
    parts = []
    for i in np.unique(group):
        indices, local = np.unique(faces[group == i].ravel(), return_inverse=True)
        verts = points[indices]
        if np.linalg.matrix_rank(verts - verts.mean(0)) != 3:
            raise ValueError(f"Degenerate convex hull {name}/{i}")
        label = "scan"
        if name == "skillet":
            label = (
                "floor" if i == 0 else ("handle" if i >= 100 else ("heel" if i <= 36 else "wall"))
            )
        parts.append(
            (
                f"{label}_{i:03}",
                verts,
                local.reshape(-1, 3),
                model.visual.uv[indices],
                model.vertex_normals[indices],
            )
        )
    return parts


def surface(stage, name):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
        {"skillet": 0.34, "lemon": 0.55, "coaster": 0.68}[name]
    )
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Color")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(f"../textures/{TASK}_{name}.jpg")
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


def collision(prim, material):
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
        materials = [
            physics_material(stage, path, *friction[:2])
            for path, friction in zip(
                ("/Grip", "/Fruit", "/Stone", "/Floor"), (GRIP, FRUIT, STONE, FLOOR), strict=True
            )
        ]
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    base = ("" if physical else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for i, name in enumerate(BODIES):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        origin = Gf.Vec3d(*(DESK + START[i] * 0.001))
        if physical:
            obj.AddTranslateOp().Set(origin)
            obj.AddOrientOp().Set(Gf.Quatf(1))
            body = obj.GetPrim()
            rb = UsdPhysics.RigidBodyAPI.Apply(body)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            mass = UsdPhysics.MassAPI.Apply(body)
            mass.CreateMassAttr(MASSES[i])
            physx(body, "RigidBody", "sleepThreshold", 0.0)
            physx(body, "ContactReport", "threshold", 0.0)
        else:
            matrix = Gf.Matrix4d(1)
            obj.AddTransformOp().Set(matrix.SetTranslateOnly(origin))
            material = surface(stage, name)
        for key, points, faces, uv, normals in items[name]:
            prim = mesh(stage, path + "/" + key, points, faces)
            if physical:
                collision(prim, materials[3 if key.startswith("floor") else i])
                continue
            if normals is not None:
                shape = UsdGeom.Mesh(prim)
                shape.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype("f")))
                shape.SetNormalsInterpolation("vertex")
            st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            )
            st.Set(Vt.Vec2fArray.FromNumpy(np.array(uv, dtype="f")))
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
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
    for name, eye, focus, focal in [
        ("Overview", (-0.64, 1.89, 1.79), (0, 0.36, 1.09), 23),
        ("Detail", (0.65, 1.28, 1.875), (0.00, 0.415, 0.99), 30),
        ("Profile", (-1.02, 0.81, 1.20), (-0.01, 0.4, 1.0), 27),
        ("Grip", (0.03, 1.13, 1.30), (0.01, 0.46, 0.96), 26),
        ("Support", (-0.25, 0.84, 1.055), (-0.065, 0.518, 0.932), 25),
        ("Handle", (0.52, 0.69, 1.13), (0.232, 0.368, 0.964), 32),
        ("Finish", (0.08, 1.36, 1.98), (-0.025, 0.55, 0.92), 27),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + name)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        cam.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*focus), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {
                "position": Gf.Vec3d(0.65, 1.28, 1.875),
                "target": Gf.Vec3d(0.00, 0.415, 0.99),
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
