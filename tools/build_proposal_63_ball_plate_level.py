"""Build the scanned platter, golf ball and stone coaster for a two-handed carry."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_common import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from revobench.tabletop.verify_level import (
    BALL_MM,
    BODIES,
    DESK,
    MASSES,
    MATERIALS,
    MODELS,
    SCALE,
    START,
    TASK,
)

ROOT = MODELS.parent
SCANS = {
    "platter": (
        "029_plate/textured.obj",
        "bbf0a5d5ff0b2c2c19207246cb47dc253f14903e443477173c08ec3a0feb2502",
    ),
    "golf": (
        "058_golf_ball/textured.obj",
        "3ad35c9f456a3cc1af204175ce92ca382587c7adb535aed9fe38f45a7e9e8693",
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
    # Uniform scales preserve the raised lip and the very shallow scanned well.
    # Use a 30 cm serving plate to leave room for the 20 mm thick fingertips.
    scale = {
        "platter": SCALE,
        "coaster": 110 / model.extents.max(),
        "golf": 2 * BALL_MM / model.extents.max(),
    }[name]
    points = (model.vertices - model.bounds.mean(0)) * scale
    if name != "golf":
        points[:, 2] -= points[:, 2].min()
    model.vertices = points
    image.convert("RGB").save(ROOT / "textures" / f"{TASK}_{name}.jpg", quality=94, subsampling=0)
    print(name, np.ptp(points, axis=0))
    faces = model.faces
    if name == "coaster":
        return [("scan", points, faces, model.visual.uv, model.vertex_normals)]

    center = points[faces].mean(axis=1)
    if name == "golf":
        # Keep the ball round through convex cooking of the small dimpled scan.
        group = np.argmax(np.column_stack((center, -center)), axis=1)
    else:
        # Assign every triangle exactly once. Separate the shallow well, steep
        # transition, flange and rolled edge so convex cooking cannot cap the dish.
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
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
        {"platter": 0.34, "golf": 0.55, "coaster": 0.68}[name]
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


def coaster_inertia(mass, points, faces):
    """Integrate the stone scan in metres, excluding air under the convex hull."""
    stone = trimesh.Trimesh((points * 0.001).astype("f"), faces)
    if not stone.is_volume:
        raise ValueError("Expected a closed coaster scan")
    stone.density = mass.GetMassAttr().Get() / stone.volume
    if not 2200 <= stone.density <= 2500:
        raise ValueError("Expected stone density at the serving scale")
    moments, axes = np.linalg.eigh(stone.moment_inertia)
    axes[:, 0] *= np.linalg.det(axes)
    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*stone.center_mass))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))


def build(items, physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        materials = [
            physics_material(stage, path, *friction[:2])
            for path, friction in zip(("/Ceramic", "/Ball", "/Stone"), MATERIALS, strict=True)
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
            if name == "golf":
                # Use solid-ball inertia about the centre, independent of tessellation.
                mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.4 * MASSES[i] * (BALL_MM * 0.001) ** 2))
                mass.CreatePrincipalAxesAttr(Gf.Quatf(1))
            elif name == "coaster":
                vertices, triangles = items[name][0][1:3]
                coaster_inertia(mass, vertices, triangles)
            physx(body, "RigidBody", "sleepThreshold", 0.0)
            physx(body, "ContactReport", "threshold", 0.0)
        else:
            matrix = Gf.Matrix4d(1)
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
        ("Overview", (-0.64, 1.89, 1.79), (0, 0.31, 1.09), 23),
        ("Detail", (0.18, 1.37, 1.64), (0, 0.32, 0.98), 27),
        ("Profile", (-1.05, 0.95, 1.14), (0, 0.34, 0.98), 27),
        ("Grip", (0.03, 1.00, 1.22), (0, 0.34, 0.96), 26),
        ("Finish", (0.08, 1.36, 1.98), (0, 0.47, 0.92), 27),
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
                "position": Gf.Vec3d(0.18, 1.37, 1.64),
                "target": Gf.Vec3d(0, 0.32, 0.98),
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
