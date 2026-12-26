"""Build a hardcover, soup can, serving tray and golf ball from Objects/ with PYTHONPATH=src."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import physics_material
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.optimize import least_squares

from revobench.tabletop.verify_book_ramp import (
    BODIES,
    MASSES,
    MATERIALS,
    MODELS,
    ORIGIN,
    RADIUS,
    SIZE,
    START,
    TASK,
)

ROOT = MODELS.parent
SOURCES = (
    "155_book/base1.glb",
    "005_tomato_soup_can/textured.obj",
    "130_tray/base3.glb",
    "058_golf_ball/textured.obj",
)


def diffuse(source):
    if source.suffix == ".obj":
        return source.with_name("texture_map.png").read_bytes()
    data = source.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + length])
    image = next(v for v in doc["images"] if v["name"] == "texture_diffuse")
    view = doc["bufferViews"][image["bufferView"]]
    start = 28 + length + view.get("byteOffset", 0)
    return data[start : start + view["byteLength"]]


def scan(name, source):
    (ROOT / "textures" / f"{TASK}_{name}.png").write_bytes(diffuse(source))
    (mesh,) = trimesh.load(source, force="scene", process=False).dump()
    points = mesh.vertices.copy()
    normals = mesh.vertex_normals.copy()
    groups = {"scan": mesh.faces}
    if source.suffix == ".glb":
        points = points[:, [0, 2, 1]] * [1, -1, 1]
        normals = normals[:, [0, 2, 1]] * [1, -1, 1]
    if name == "tray":
        # Separate the basin from the four rising sides before cooking hulls.
        # Each triangle belongs to exactly one patch, in both USD layers.
        triangles = points[mesh.faces]
        x, y, _ = triangles.mean(axis=1).T
        zone = np.argmax(np.stack([x - 0.77, -x - 0.77, y - 0.63, -y - 0.63]), axis=0) + 1
        zone[triangles[:, :, 2].max(axis=1) < 0.081] = 0
        groups = {
            part: mesh.faces[zone == i]
            for i, part in enumerate(("floor", "entry", "far", "north", "south"))
        }
    if name == "golf":
        points *= 1000
        fit = least_squares(
            lambda p: np.linalg.norm(points - p[:3], axis=1) - p[3],
            np.r_[points.mean(0), RADIUS],
        ).x
        points = (points - fit[:3]) * (RADIUS / fit[3])
    else:
        # A narrow hardcover lets the thumb oppose the page edges directly.
        scale = np.array(SIZE[BODIES.index(name)]) / np.ptp(points, axis=0)
        points -= (points.max(0) + points.min(0)) / 2
        points *= scale
        normals /= scale
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    parts = []
    for part, faces in groups.items():
        ids, indices = np.unique(faces.ravel(), return_inverse=True)
        parts.append((part, points[ids], indices, normals[ids], mesh.visual.uv[ids]))
    return parts


def collide(prim, material):
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def paint(stage, name):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    types = Sdf.ValueTypeNames
    reader = UsdShade.Shader.Define(stage, path + "/read")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", types.String).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/atlas")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", types.Asset).Set(Sdf.AssetPath(f"../textures/{TASK}_{name}.png"))
    tex.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
    tex.CreateInput("st", types.Float2).ConnectToSource(reader.CreateOutput("result", types.Float2))
    shader = UsdShade.Shader.Define(stage, path + "/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", types.Color3f).ConnectToSource(
        tex.CreateOutput("rgb", types.Float3)
    )
    shader.CreateInput("roughness", types.Float).Set(0.47 if name == "can" else 0.62)
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", types.Token))
    return mat


def build(physical, scans):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        # Rubber is defined on the native robot layer. Keep its compliance.
        rubber = stage.OverridePrim("/Rubber")
        rubber.CreateAttribute(
            "physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token, False
        ).Set("max")
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    prefix = "" if physical else "/World"
    UsdGeom.Xform.Define(stage, prefix + "/Objects")
    for name, xy, mass in zip(BODIES, START, MASSES, strict=True):
        path = prefix + "/Objects/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        height = RADIUS if name == "golf" else -min(part[1][:, 2].min() for part in scans[name])
        pos = ORIGIN + np.array([*xy, height + 0.08]) / 1000
        if physical:
            obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
            obj.AddOrientOp().Set(Gf.Quatf(1))
            prim = obj.GetPrim()
            body = UsdPhysics.RigidBodyAPI.Apply(prim)
            body.CreateRigidBodyEnabledAttr(True)
            body.CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
            prim.CreateAttribute(
                "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False
            ).Set(False)
            physx(prim, "RigidBody", "sleepThreshold", 0.0)
            physx(prim, "ContactReport", "threshold", 0.0)
            material = physics_material(
                stage, "/" + name.title(), *MATERIALS[BODIES.index(name)][:2]
            )
            if name == "golf":
                # As in the baseball task, fit a sphere to the actual ball scan.
                sphere = UsdGeom.Sphere.Define(stage, path + "/sphere")
                sphere.CreateRadiusAttr(RADIUS / 1000)
                collide(sphere.GetPrim(), material)
                continue
        else:
            obj.AddTransformOp().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(*pos)))
            material = paint(stage, name)
        for part, points, indices, normals, uv in scans[name]:
            mesh = UsdGeom.Mesh.Define(stage, path + "/" + part)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((points / 1000).astype(np.float32)))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(indices) // 3)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.astype(np.int32)))
            mesh.CreateSubdivisionSchemeAttr("none")
            prim = mesh.GetPrim()
            binding = UsdShade.MaterialBindingAPI.Apply(prim)
            if physical:
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
                prim.AddAppliedSchema("PhysxConvexHullCollisionAPI")
                prim.CreateAttribute(
                    "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, False
                ).Set(192)
                collide(prim, material)
            else:
                mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
                mesh.SetNormalsInterpolation("vertex")
                UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
                ).Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
                binding.Bind(material)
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
    for view, eye, look, focal in [
        ("Overview", [0.41, 1.82, 1.73], [0, 0.34, 1.09], 22),
        ("Profile", [0.98, 1.27, 1.28], [0, 0.38, 1.02], 24),
        ("Detail", [-0.05, 1.19, 1.56], [-0.085, 0.45, 0.908], 29),
        ("Grip", [0.18, 0.77, 1.14], [-0.072, 0.33, 0.89], 32),
        ("Build", [0.26, 1.06, 1.16], [-0.037, 0.505, 0.928], 31),
        ("Pickup", [0.582, 0.313, 0.929], [0.188, 0.394, 0.886], 30),
        ("Release", [-0.332, 0.348, 1.092], [0.031, 0.53, 0.951], 32),
        ("Crest", [0.453, 0.356, 1.102], [0.026, 0.53, 0.943], 31),
        ("Landing", [-0.242, 1.156, 1.342], [-0.15, 0.534, 0.883], 30),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + view)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {
                "position": Gf.Vec3d(-0.05, 1.19, 1.56),
                "target": Gf.Vec3d(-0.085, 0.45, 0.908),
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
    path = ROOT / "scenes" / f"{TASK}.usda"
    path.write_text(out.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", type=Path)
    source = parser.parse_args().objects
    scans = {name: scan(name, source / file) for name, file in zip(BODIES, SOURCES, strict=True)}
    build(True, scans)
    build(False, scans)
    scene()
