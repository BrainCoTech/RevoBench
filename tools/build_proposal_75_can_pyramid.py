"""Build three horizontal cans from the original tomato soup scan (dimensions in mm)."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

from revobench.tabletop.verify_can_pyramid import (
    BODIES,
    FRICTION,
    MASS,
    MODELS,
    RADIUS,
    START,
    TABLE,
    TASK,
)

ROOT = MODELS.parent
SOURCES = {
    "textured.obj": "c14d31782bc69de23b572756f9bbcaa86d55bb4e724e0b8af80737da4b6e34f5",
    "texture_map.png": "221306ee224fa52e7d768999179c2442354ed8afd0475b89b463261dc6fc7990",
}


def scan(folder):
    src = folder / "005_tomato_soup_can"
    for name, digest in SOURCES.items():
        if hashlib.sha256((src / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source {name}")
    can = trimesh.load(src / "textured.obj", force="mesh", process=False)
    # Rotate -90 degrees around X. Keep all scan vertices (including UV seams)
    # at source scale, about the fitted centreline of the can.
    x, y, z = (can.vertices * 1000 - [-9.17, 84.02, 51.0065]).T
    (ROOT / "textures" / f"{TASK}.png").write_bytes((src / "texture_map.png").read_bytes())
    return np.column_stack((x, z, -y)), can.faces, can.visual.uv


def shell():
    """Convex barrel plus the two annular beads, leaving the ends recessed.

    The scan's cap centres are at -46.75 and +44.75 mm. A single convex
    hull across the rolled edges would put contacts in mid-air at both ends.
    """
    # 28 facets give a 0.213 mm chord error, within the contact offset.
    theta = (np.arange(29) + 0.5) * (2 * np.pi / 28)
    circle = np.column_stack((np.sin(theta), np.cos(theta)))

    def profile(units, section):
        return np.vstack(
            [
                np.column_stack((units[:, 0] * r, np.full(len(units), y), units[:, 1] * r))
                for y, r in section
            ]
        )

    yield "barrel", profile(circle[:-1], [(-46.75, RADIUS), (44.75, RADIUS)])
    rims = {
        "bottom": [(-46.75, 23), (-50.7, 30), (-50.7, 32), (-46.75, 33.2)],
        "lid": [(44.75, 30), (50.65, 32), (50.65, 33.3), (44.75, 33.7)],
    }
    for name, section in rims.items():
        for i in range(14):
            yield f"{name}_{i:02}", profile(circle[2 * i : 2 * i + 3], section)


def surface(stage):
    path = "/World/Looks/Can"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.46)
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Atlas")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"../textures/{TASK}.png"))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def build(data, physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        desk = UsdPhysics.MaterialAPI.Get(stage, "/Table/Surface")
        desk.CreateStaticFrictionAttr(FRICTION[0])
        desk.CreateDynamicFrictionAttr(FRICTION[1])
        material = physics_material(stage, "/CanSurface", *FRICTION[:2])
        shapes = [(key, trimesh.convex.convex_hull(points)) for key, points in shell()]
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        material = surface(stage)
        points, faces, uv = data
    base = ("" if physical else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for name, (x, y) in zip(BODIES, START, strict=True):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        xyz = Gf.Vec3d(float(x), float(y), TABLE + RADIUS + 0.12) * 0.001
        if not physical:
            obj.AddTransformOp().Set(Gf.Matrix4d().SetTranslate(xyz))
            visual = mesh(stage, path + "/scan", points, faces)
            UsdGeom.PrimvarsAPI(visual).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            ).Set(Vt.Vec2fArray.FromNumpy(uv.astype("f")))
            UsdShade.MaterialBindingAPI.Apply(visual).Bind(material)
            continue
        obj.AddTranslateOp().Set(xyz)
        obj.AddOrientOp().Set(Gf.Quatf(1))
        prim = obj.GetPrim()
        body = UsdPhysics.RigidBodyAPI.Apply(prim)
        body.CreateRigidBodyEnabledAttr(True)
        body.CreateKinematicEnabledAttr(False)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(MASS)
        prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False).Set(
            False
        )
        physx(prim, "RigidBody", "sleepThreshold", 0.0)
        physx(prim, "ContactReport", "threshold", 0.0)
        for key, hull in shapes:
            shape = mesh(stage, path + "/" + key, hull.vertices, hull.faces)
            UsdPhysics.MeshCollisionAPI.Apply(shape).CreateApproximationAttr("convexHull")
            UsdPhysics.CollisionAPI.Apply(shape).CreateCollisionEnabledAttr(True)
            physx(shape, "Collision", "contactOffset", 0.00025)
            physx(shape, "Collision", "restOffset", 0.0)
            UsdShade.MaterialBindingAPI.Apply(shape).Bind(material, materialPurpose="physics")
            if key == "barrel":
                shape.AddAppliedSchema("PhysxConvexHullCollisionAPI")
                shape.CreateAttribute(
                    "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, False
                ).Set(192)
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
        ("Overview", [0.47, 1.89, 1.68], [0, 0.21, 1.12], 21),
        ("Profile", [1.84, 0.52, 1.43], [0, 0.27, 1.1], 23),
        ("Detail", [0.54, 1.44, 1.36], [0.05, 0.445, 0.969], 24),
        ("Grasp", [-0.43, 0.91, 1.015], [-0.19, 0.48, 0.91], 32),
        ("Lift", [0.54, 0.85, 1.05], [0.245, 0.47, 0.939], 29),
        ("Saddle", [0.115, 0.994, 1.006], [0, 0.48, 0.921], 34),
        ("Final", [-0.246, 0.849, 1.044], [0, 0.48, 0.879], 37),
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
            "Perspective": {"position": Gf.Vec3d(*views[2][1]), "target": Gf.Vec3d(*views[2][2])},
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
    data = scan(parser.parse_args().objects)
    build(data, False)
    build(data, True)
    scene()
