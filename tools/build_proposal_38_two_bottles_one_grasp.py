"""Build the three free scans. Run with PYTHONPATH=src and the upstream Objects folder."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

from revobench.tabletop.verify_bottles import (
    BASIS,
    BODIES,
    FRICTION,
    MASSES,
    MODELS,
    ORIGIN,
    START,
    TASK,
    YAW,
)

ROOT = MODELS.parent
# Millimetres per source unit. The perfume scan is a squat flask, the oil a tall pump.
SCANS = {
    "perfume": (
        "216_perfume/base3.glb",
        34.5,
        "80c33fc38aab86fcfa1a6a75bd206085b694f6d853551a2a456baddbcdf592ea",
    ),
    "oil": (
        "211_hydrating-oil/base5.glb",
        50.5,
        "71b565870357296f673c5fcdcff33bd65aacd1b598a0773bf2415eb538f54ad3",
    ),
    "plate": (
        "029_plate/textured.obj",
        918.0,
        "bbf0a5d5ff0b2c2c19207246cb47dc253f14903e443477173c08ec3a0feb2502",
    ),
}


def scan(folder, name):
    source, scale, digest = SCANS[name]
    path = folder / source
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected scan for {name}")
    model = trimesh.load(path, process=False)
    if name == "plate":
        image = model.visual.material.image
        vertices = model.vertices
    else:
        model = model.to_geometry()
        image = model.visual.material.baseColorTexture
        vertices = model.vertices[:, [0, 2, 1]] * [1, -1, 1]  # glTF Y up
    points = vertices * scale
    points -= (points.min(0) + points.max(0)) / 2
    points[:, 2] -= points[:, 2].min()
    image.save(ROOT / "textures" / f"{TASK}_{name}.png")
    print(name, np.ptp(points, axis=0))
    if name != "plate":
        return [("scan", points, model.faces, model.visual.uv, None)]

    # Keep the thin scanned dish open. Partition its original triangles, once
    # each, into the floor, sloping wall and lip. Each sector gets its own
    # convex cooking pass on exactly the vertices referenced by those faces.
    faces = model.faces
    center = points[faces].mean(axis=1)
    radius = np.linalg.norm(center[:, :2], axis=1)
    azimuth = np.arctan2(center[:, 1], center[:, 0])
    sector = np.floor((azimuth % (2 * np.pi)) * 16 / (2 * np.pi)).astype(int)
    band = np.searchsorted([26, 69, 81, 93], radius)
    group = np.where(band == 0, 0, 1 + 16 * (band - 1) + sector)
    parts = []
    for i in np.unique(group):
        indices, local = np.unique(faces[group == i].ravel(), return_inverse=True)
        parts.append(
            (
                f"dish_{i:02}",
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
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
        {"perfume": 0.27, "oil": 0.39, "plate": 0.34}[name]
    )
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


def collision(prim, material, dish):
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    api = UsdPhysics.MeshCollisionAPI.Apply(prim)
    api.CreateApproximationAttr("convexHull" if dish else "convexDecomposition")
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
    if dish:
        return
    prim.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
    for key, value in [
        ("maxConvexHulls", 64),
        ("hullVertexLimit", 64),
        ("voxelResolution", 4000000),
        ("errorPercentage", 0.02),
        ("shrinkWrap", True),
    ]:
        types = {
            bool: Sdf.ValueTypeNames.Bool,
            int: Sdf.ValueTypeNames.Int,
            float: Sdf.ValueTypeNames.Float,
        }
        prim.CreateAttribute(
            "physxConvexDecompositionCollision:" + key, types[type(value)], False
        ).Set(value)


def build(items, physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        bottle = physics_material(stage, "/Bottle", *FRICTION[0])
        plate = physics_material(stage, "/Ceramic", *FRICTION[2])
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    base = ("" if physical else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for name, mass, center in zip(BODIES, MASSES, START, strict=True):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        origin = Gf.Vec3d(*(ORIGIN + BASIS @ center * 0.001))
        if physical:
            obj.AddTranslateOp().Set(origin)
            angle = np.deg2rad(YAW / 2)
            obj.AddOrientOp().Set(Gf.Quatf(float(np.cos(angle)), 0, 0, float(np.sin(angle))))
            body = obj.GetPrim()
            rb = UsdPhysics.RigidBodyAPI.Apply(body)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(body).CreateMassAttr(mass)
            physx(body, "RigidBody", "sleepThreshold", 0.0)
            physx(body, "ContactReport", "threshold", 0.0)
        else:
            matrix = Gf.Matrix4d(1).SetRotate(Gf.Matrix3d(BASIS.T.tolist()))
            obj.AddTransformOp().Set(matrix.SetTranslateOnly(origin))
            material = surface(stage, name)
        for key, points, faces, uv, normals in items[name]:
            prim = mesh(stage, path + "/" + key, points, faces)
            if physical:
                collision(prim, plate if name == "plate" else bottle, name == "plate")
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
        ("Overview", (-0.52, 1.75, 1.79), (0.06, 0.4, 1.08), 23),
        ("Detail", (-0.30, 0.91, 1.22), (0.113, 0.49, 0.915), 24),
        ("Profile", (-0.52, 0.62, 1.017), (0.103, 0.49, 0.913), 31),
        ("Grasp", (-0.225, 0.467, 1.041), (0.141, 0.49, 0.967), 32),
        ("Thumb", (-0.28, 0.182, 1.135), (0.131, 0.49, 0.943), 32),
        ("Reverse", (-0.172, 0.065, 1.175), (0.129, 0.49, 0.91), 25),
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
                "position": Gf.Vec3d(-0.30, 0.91, 1.22),
                "target": Gf.Vec3d(0.113, 0.49, 0.915),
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
