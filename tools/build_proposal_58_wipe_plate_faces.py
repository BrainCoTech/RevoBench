"""Build the matching scanned surfaces and collision sectors for the two-sided wipe."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

from revobench.tabletop.verify_faces import (
    BODIES,
    DESK,
    MASSES,
    MATERIALS,
    MODELS,
    SCALE,
    START,
    TASK,
    YAW,
)

ROOT = MODELS.parent
SCANS = {
    "dish": (
        "029_plate/textured.obj",
        "bbf0a5d5ff0b2c2c19207246cb47dc253f14903e443477173c08ec3a0feb2502",
    ),
    "pad": (
        "026_sponge/textured.obj",
        "1af5c8a8da382ee1f437320c9717e0b27ecf31a5354a578206e5dd10da172867",
    ),
}


def scan(folder, name):
    source, digest = SCANS[name]
    path = folder / source
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected scan for {name}")
    model = trimesh.load(path, process=False)
    # Millimetres. Keep the footprint aspect ratio and use a 27.5 mm kitchen sponge.
    scale = SCALE if name == "dish" else [750, 750, 27.5 / np.ptp(model.vertices[:, 2])]
    points = model.vertices * scale
    points -= (points.min(0) + points.max(0)) / 2
    points[:, 2] -= points[:, 2].min()
    model.vertices = points
    model.visual.material.image.convert("RGB").save(
        ROOT / "textures" / f"{TASK}_{name}.jpg", quality=94, subsampling=0
    )
    print(name, np.ptp(points, axis=0))
    faces = model.faces
    if name == "pad":
        return [("scan", points, faces, model.visual.uv, model.vertex_normals)]

    # Assign every triangle exactly once. Separate the shallow well, steep
    # transition, flange and rolled edge so convex cooking cannot cap the dish.
    center = points[faces].mean(axis=1)
    radius = np.linalg.norm(center[:, :2], axis=1)
    azimuth = np.arctan2(center[:, 1], center[:, 0])
    sector = np.floor((azimuth % (2 * np.pi)) * 20 / (2 * np.pi)).astype(int)
    band = np.searchsorted(np.array([30, 81, 96, 121]) * SCALE / 1000, radius)
    group = np.where(band == 0, 0, 1 + 20 * (band - 1) + sector)
    parts = []
    for i in np.unique(group):
        indices, local = np.unique(faces[group == i].ravel(), return_inverse=True)
        parts.append(
            (
                f"sector_{i:02}",
                points[indices],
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
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set({"dish": 0.34, "pad": 0.91}[name])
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
            for path, friction in zip(("/Ceramic", "/Sponge"), MATERIALS, strict=True)
        ]
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    base = ("" if physical else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for i, name in enumerate(BODIES):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        origin = Gf.Vec3d(*(DESK + START[i] * 0.001))
        angle = np.deg2rad(YAW[i] / 2)
        if physical:
            obj.AddTranslateOp().Set(origin)
            obj.AddOrientOp().Set(Gf.Quatf(float(np.cos(angle)), 0, 0, float(np.sin(angle))))
            body = obj.GetPrim()
            rb = UsdPhysics.RigidBodyAPI.Apply(body)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(body).CreateMassAttr(MASSES[i])
            physx(body, "RigidBody", "sleepThreshold", 0.0)
            physx(body, "ContactReport", "threshold", 0.0)
        else:
            matrix = Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), YAW[i]))
            obj.AddTransformOp().Set(matrix.SetTranslateOnly(origin))
            material = surface(stage, name)
        for key, points, faces, uv, normals in items[name]:
            prim = mesh(stage, path + "/" + key, points, faces)
            if physical:
                collision(prim, materials[i])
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
        ("Overview", (-0.52, 1.86, 1.84), (-0.05, 0.30, 1.08), 23),
        ("Detail", (0.15, 1.43, 1.73), (-0.08, 0.32, 1.01), 24),
        ("Rim", (-1.05, 0.23, 1.05), (-0.49, 0.09, 0.91), 32),
        ("Inside", (-0.54, 0.84, 1.36), (-0.24, 0.38, 1.015), 33),
        ("Turn", (-0.44, 1.30, 1.36), (-0.12, 0.38, 1.06), 26),
        ("Outside", (-0.35, 1.00, 1.13), (-0.17, 0.38, 0.995), 30),
        ("Finish", (0.05, 1.47, 2.03), (-0.10, 0.30, 0.96), 26),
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
                "position": Gf.Vec3d(0.15, 1.43, 1.73),
                "target": Gf.Vec3d(-0.08, 0.32, 1.01),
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
