"""Build the bottom-book scene from the three original GLBs in Objects/."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
MODELS = ROOT / "models"
TASK = "proposal_31_bottom_book"
ORIGIN = np.array([0, 0.6, 0.8225])
SOURCES = {
    "book": "155_book/base1.glb",
    "notebook": "196_notebook/base2.glb",
    "clock": "157_alarm-clock/base5.glb",
}
BOOK = (-28, -142)
NOTE = (-77, -142)
DIAL = (NOTE[0] + 41.5, NOTE[1] - 10)
WIDTH = 106
THICKNESS = 18
HEIGHT = 85
MASSES = (0.49, 0.15, 0.125)


def scan(name, source):
    # Preserve the original PNG data, UV seams, winding and authored normals.
    data = source.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + length])
    image = next(v for v in doc["images"] if v["name"] == "texture_diffuse")
    view = doc["bufferViews"][image["bufferView"]]
    start = 28 + length + view.get("byteOffset", 0)
    texture = ROOT / "textures" / f"{TASK}_{name}.png"
    texture.write_bytes(data[start : start + view["byteLength"]])
    (mesh,) = trimesh.load(source, force="scene", process=False).dump()
    points = mesh.vertices[:, [0, 2, 1]] * [1, -1, 1]
    normals = mesh.vertex_normals[:, [0, 2, 1]] * [1, -1, 1]
    groups = {name + "_mesh": mesh.faces}
    if name == "book":
        points *= 232 / np.ptp(points[:, 0])
    elif name == "notebook":
        # The narrow bookmark extends beyond the page block. Give it its own
        # hull so the air between the ribbon and the cover stays empty.
        ribbon = points[mesh.faces, 0].min(1) < -0.55
        groups = {"journal": mesh.faces[~ribbon], "ribbon": mesh.faces[ribbon]}
        ratio = WIDTH / np.ptp(points[:, 1])
        scale = np.array([ratio, ratio, THICKNESS / np.ptp(points[:, 2])])
        points *= scale
        normals /= scale
    else:
        # Level the two pairs of feet, then turn the dial toward the reader.
        rotation = Rotation.from_euler("xz", [2.9, 90], degrees=True)
        points = rotation.apply(points)
        normals = rotation.apply(normals)
        points *= HEIGHT / np.ptp(points[:, 2])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    main = points[next(iter(groups.values())).ravel()]
    points -= (main.max(0) + main.min(0)) / 2
    parts = []
    for part, faces in groups.items():
        ids, indices = np.unique(faces.ravel(), return_inverse=True)
        parts.append((part, points[ids], indices, normals[ids], mesh.visual.uv[ids]))
    return parts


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
    shader.CreateInput("roughness", types.Float).Set(0.47 if name == "clock" else 0.62)
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", types.Token))
    return mat


def friction(stage, name):
    mat = UsdShade.Material.Define(stage, "/" + name + "_finish")
    prim = mat.GetPrim()
    api = UsdPhysics.MaterialAPI.Apply(prim)
    static, dynamic = (0.30, 0.25) if name == "book" else (0.85, 0.75)
    api.CreateStaticFrictionAttr(static)
    api.CreateDynamicFrictionAttr(dynamic)
    api.CreateRestitutionAttr(0.0)
    # Use the lower coefficient against the polished book. The clock shares
    # the notebook finish. The Public desk multiplies by its unit friction.
    if name == "notebook":
        prim.AddAppliedSchema("PhysxMaterialAPI")
        prim.CreateAttribute(
            "physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token, False
        ).Set("min")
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
    floor = 0
    for name, xy, mass in zip(SOURCES, (BOOK, NOTE, DIAL), MASSES, strict=True):
        path = prefix + "/Objects/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        height = np.ptp(scans[name][0][1][:, 2])
        pos = ORIGIN + np.array([*xy, floor + height / 2 + 0.06]) / 1000
        floor += height + 0.06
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
            material = friction(stage, name)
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
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
                prim.AddAppliedSchema("PhysxConvexHullCollisionAPI")
                prim.CreateAttribute(
                    "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, False
                ).Set(192)
                physx(prim, "Collision", "contactOffset", 0.00025)
                physx(prim, "Collision", "restOffset", 0.0)
                binding.Bind(material, materialPurpose="physics")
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
        ("Overview", [0.47, 1.63, 1.63], [0, 0.35, 1.08], 21),
        ("Profile", [0.91, 0.96, 1.15], [0, 0.39, 1.00], 22),
        ("Detail", [0.46, 1.05, 1.39], [0.03, 0.44, 0.93], 29),
        ("Unload", [0.36, 0.94, 1.025], [-0.01, 0.448, 0.898], 33),
        ("Books", [0.43, 0.86, 1.34], [0.05, 0.46, 0.874], 29),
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
                "position": Gf.Vec3d(0.46, 1.05, 1.39),
                "target": Gf.Vec3d(0.03, 0.44, 0.93),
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
    scans = {name: scan(name, source / file) for name, file in SOURCES.items()}
    build(True, scans)
    build(False, scans)
    scene()
