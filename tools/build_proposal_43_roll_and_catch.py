"""Build the baseball and tissue box from the upstream Objects directory.

Run with PYTHONPATH=src. Both scans retain their topology, UV seams and atlas.
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from revobench.tabletop.verify_roll import (
    BODIES,
    MASSES,
    MATERIALS,
    MODELS,
    ORIGIN,
    RADIUS,
    START,
    TASK,
)

ROOT = MODELS.parent
SOURCES = {
    "055_baseball/textured.obj": "6d544428ab3988df2e43415f397e9bf8bfe27dc7a6b2d7450902895860baaa92",
    "055_baseball/texture_map.png": "4441bf4cc4a0836ce90fa0509f8fe9fb6af7bfab6d4ccb4bd9bcd7f842512237",
    "140_tissue-box/base6.glb": "62ee51c9b2f2f42453114867c75a7442db7723dd4ed6e9c4df51143b13ba6eec",
}


def scans(folder):
    for file, digest in SOURCES.items():
        if hashlib.sha256((folder / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source {file}")
    obj, atlas, glb = (folder / file for file in SOURCES)
    (ball,) = trimesh.load(obj, force="scene", process=False).dump()
    points = ball.vertices * 1000
    # A single similarity transform preserves the original stitching relief.
    fit = least_squares(
        lambda p: np.linalg.norm(points - p[:3], axis=1) - p[3], np.r_[points.mean(0), 36]
    ).x
    leather = (points - fit[:3]) * (RADIUS / fit[3])
    (ROOT / "textures" / f"{TASK}_baseball.png").write_bytes(atlas.read_bytes())

    (box,) = trimesh.load(glb, force="scene", process=False).dump()
    paper = Rotation.from_euler("xz", [90, 78], degrees=True).apply(box.vertices) * 82
    paper -= (paper.min(0) + paper.max(0)) / 2
    raw = glb.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + size])
    image = next(i for i in doc["images"] if i["name"] == "texture_diffuse")
    view = doc["bufferViews"][image["bufferView"]]
    start = 28 + size + view.get("byteOffset", 0)
    (ROOT / "textures" / f"{TASK}_tissues.png").write_bytes(raw[start : start + view["byteLength"]])
    return [
        ([START, 0, RADIUS + 0.15], ball, leather),
        ([0, -230, 0.15 - paper[:, 2].min()], box, paper),
    ]


def surface(stage, name, prim, uv):
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        Vt.Vec2fArray.FromNumpy(uv.astype("f"))
    )
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.62)
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Atlas")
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
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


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
    for name, mass, friction, (pos, scan, points) in zip(
        BODIES, MASSES, MATERIALS, items, strict=True
    ):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        xyz = Gf.Vec3d(*(ORIGIN + np.array(pos) * 0.001))
        if not physical:
            obj.AddTransformOp().Set(Gf.Matrix4d().SetTranslate(xyz))
            visual = mesh(stage, path + "/scan", points, scan.faces)
            surface(stage, name, visual, scan.visual.uv)
            continue
        obj.AddTranslateOp().Set(xyz)
        obj.AddOrientOp().Set(Gf.Quatf(1))
        prim = obj.GetPrim()
        body = UsdPhysics.RigidBodyAPI.Apply(prim)
        body.CreateRigidBodyEnabledAttr(True)
        body.CreateKinematicEnabledAttr(False)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False).Set(
            False
        )
        physx(prim, "RigidBody", "sleepThreshold", 0.0)
        physx(prim, "ContactReport", "threshold", 0.0)
        if name == "baseball":
            sphere = UsdGeom.Sphere.Define(stage, path + "/sphere")
            sphere.CreateRadiusAttr(RADIUS * 0.001)
            shape = sphere.GetPrim()
        else:
            shape = mesh(stage, path + "/box", points, scan.faces)
            UsdPhysics.MeshCollisionAPI.Apply(shape).CreateApproximationAttr("convexHull")
        UsdPhysics.CollisionAPI.Apply(shape).CreateCollisionEnabledAttr(True)
        physx(shape, "Collision", "contactOffset", 0.00025)
        physx(shape, "Collision", "restOffset", 0.0)
        mat = physics_material(stage, "/" + name.title(), *friction[:2])
        UsdShade.MaterialBindingAPI.Apply(shape).Bind(mat, materialPurpose="physics")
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
    views = [
        ("Overview", [0.42, 1.91, 1.73], [0, 0.27, 1.13], 21),
        ("Detail", [0.06, 1.21, 1.31], [0, 0.43, 0.925], 24),
        ("Serve", [-0.08, 0.95, 1.075], [0.151, 0.46, 0.91], 32),
        ("Catch", [0.09, 0.96, 1.065], [-0.139, 0.45, 0.92], 31),
        ("Grip", [-0.70, 0.437, 1.0], [-0.145, 0.448, 0.941], 28),
        ("Ready", [0.61, 0.81, 1.36], [0.155, 0.42, 0.91], 31),
    ]
    for name, eye, look, lens in views:
        cam = UsdGeom.Camera.Define(stage, "/World/" + name)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(lens)
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {
                "position": Gf.Vec3d(*views[1][1]),
                "target": Gf.Vec3d(*views[1][2]),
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
    data = scans(parser.parse_args().objects)
    build(data, False)
    build(data, True)
    scene()
