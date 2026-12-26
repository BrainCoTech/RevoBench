"""Build the long-handled utility knife and the scanned 130_tray/base3.glb."""

import argparse
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import physics_material
from build_proposal_65_book_ramp_ball import collide, diffuse, paint
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

from revobench.tabletop.verify_handover import (
    BODIES,
    MASSES,
    MATERIALS,
    MODELS,
    ORIGIN,
    START,
    TASK,
    TRAY_SIZE,
    TRAY_XY,
)

ROOT = MODELS.parent
STEEL = (0.64, 0.69, 0.73)
BRASS = (0.76, 0.47, 0.18)
EBONY = (0.038, 0.017, 0.014)


def tray(source):
    """Reuse the book-ramp atlas and its five disjoint patches of the original scan."""
    atlas = ROOT / "textures/proposal_65_book_ramp_ball_tray.png"
    if diffuse(source) != atlas.read_bytes():
        raise ValueError("Expected the original 130_tray/base3.glb atlas")
    (mesh,) = trimesh.load(source, force="scene", process=False).dump()
    points = mesh.vertices[:, [0, 2, 1]] * [1, -1, 1]
    normals = mesh.vertex_normals[:, [0, 2, 1]] * [1, -1, 1]
    triangles = points[mesh.faces]
    x, y, _ = triangles.mean(axis=1).T
    zone = np.argmax(np.stack([x - 0.77, -x - 0.77, y - 0.63, -y - 0.63]), axis=0) + 1
    zone[triangles[:, :, 2].max(axis=1) < 0.081] = 0
    scale = np.array(TRAY_SIZE) / np.ptp(points, axis=0)
    points = (points - (points.max(0) + points.min(0)) / 2) * scale
    normals /= scale
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    for i, part in enumerate(("floor", "entry", "far", "north", "south")):
        ids, indices = np.unique(mesh.faces[zone == i].ravel(), return_inverse=True)
        yield part, points[ids], indices, normals[ids], mesh.visual.uv[ids], "Tray"


def wood():
    """Longitudinal rosewood figure, with a continuous seam around the grip."""
    rng = np.random.default_rng(76)
    x = np.linspace(-1, 1, 1536)[None]
    angle = np.linspace(0, 2 * np.pi, 512)[:, None]
    f = angle + 0.15 * np.sin(3 * x + angle) + 0.04 * np.sin(7 * x + 4 * angle)
    bands = 0.9 + 0.13 * np.sin(9 * f) + 0.06 * np.sin(43 * f + 3 * x)
    bands += 0.08 * np.sin(128 * f) + rng.normal(0, 0.03, bands.shape)
    color = bands[:, :, None] * [157, 54, 36]
    Image.fromarray(color.astype(np.uint8)).save(ROOT / "textures" / f"{TASK}_wood.png")


def knife():
    # All dimensions are in mm. A rounded rectangular section provides stable
    # flats to rest on. Each part has its own closed caps and is convex.
    sections = [
        ("butt", [(-83, 0.64), (-82, 0.87), (-80, 1)], EBONY),
        ("heel_band", [(-80, 1), (-78, 1)], BRASS),
        ("grip", [(-78, 1), (69, 1)], "Rosewood"),
        ("band", [(69, 1), (71, 1)], BRASS),
        ("ferrule", [(71, 1), (75, 1), (79, 0.76)], EBONY),
    ]
    n = 32
    theta = np.arange(n) * (2 * np.pi / n)
    uv = np.c_[np.cos(theta), np.sin(theta)]
    ring = np.sign(uv) * np.sqrt(np.abs(uv)) * [9, 10]
    for name, profile, finish in sections:
        p = np.vstack([np.column_stack([np.full(n, x), ring * r]) for x, r in profile])
        faces = []
        for k in range(len(profile) - 1):
            for i in range(n):
                a, b = k * n + i, k * n + (i + 1) % n
                faces.extend([(a, b, b + n), (a, b + n, a + n)])
        end = (len(profile) - 1) * n
        for i in range(1, n - 1):
            faces.extend([(0, i + 1, i), (end, end + i, end + i + 1)])
        mesh = trimesh.Trimesh(p, faces, process=False)
        st = np.column_stack([(p[:, 0] + 78) / 147, np.tile(theta / (2 * np.pi), len(profile))])
        yield name, p, mesh.faces, mesh.vertex_normals, st, finish

    # The spine, ground faces and honed edge converge on a rounded point.
    points = []
    for x, spine, edge, half in [
        (79, 7.5, -6.5, 1.45),
        (85, 10.5, -13, 1.45),
        (132, 10.5, -12, 1.25),
        (151, 10.2, -9, 1.0),
        (166, 9.4, -4, 0.7),
        (175, 8.0, 3.3, 0.38),
        (177, 7.2, 6.5, 0.16),
    ]:
        for sign in (-1, 1):
            points.extend(
                [(x, spine, sign * half), (x, edge + 3, sign * half * 0.58), (x, edge, sign * 0.10)]
            )
    blade = trimesh.convex.convex_hull(np.asarray(points))
    yield "blade", blade.vertices, blade.faces, None, None, STEEL


def finish(stage, name, color):
    if color == "Tray":
        return paint(stage, "tray")
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    types = Sdf.ValueTypeNames
    shader = UsdShade.Shader.Define(stage, path + "/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    rgb = shader.CreateInput("diffuseColor", types.Color3f)
    if color == "Rosewood":
        reader = UsdShade.Shader.Define(stage, path + "/read")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", types.String).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/grain")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", types.Asset).Set(Sdf.AssetPath(f"../textures/{TASK}_wood.png"))
        tex.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
        tex.CreateInput("st", types.Float2).ConnectToSource(
            reader.CreateOutput("result", types.Float2)
        )
        rgb.ConnectToSource(tex.CreateOutput("rgb", types.Float3))
    else:
        rgb.Set(Gf.Vec3f(*color))
    metal = color in (STEEL, BRASS)
    shader.CreateInput("metallic", types.Float).Set(0.82 if metal else 0)
    shader.CreateInput("roughness", types.Float).Set(0.27 if metal else 0.41)
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", types.Token))
    return mat


def build(physical, objects):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        materials = {k: physics_material(stage, "/" + k, *mu) for k, mu in MATERIALS.items()}
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    prefix = "" if physical else "/World"
    UsdGeom.Xform.Define(stage, prefix + "/Objects")
    for name, mass, parts in zip(BODIES, MASSES, objects, strict=True):
        path = prefix + "/Objects/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        x, y, angle = START if name == "knife" else (*TRAY_XY, 0)
        pos = ORIGIN + np.array([x, y, 0.08 - min(part[1][:, 2].min() for part in parts)]) / 1000
        rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), angle)
        if physical:
            obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
            obj.AddOrientOp().Set(Gf.Quatf(rot.GetQuat()))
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
        else:
            obj.AddTransformOp().Set(Gf.Matrix4d().SetRotate(rot).SetTranslateOnly(Gf.Vec3d(*pos)))
        for part, points, indices, normals, uv, color in parts:
            mesh = UsdGeom.Mesh.Define(stage, path + "/" + part)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((points / 1000).astype(np.float32)))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (indices.size // 3)))
            mesh.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(indices.ravel().astype(np.int32))
            )
            mesh.CreateSubdivisionSchemeAttr("none")
            prim = mesh.GetPrim()
            if physical:
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
                prim.AddAppliedSchema("PhysxConvexHullCollisionAPI")
                prim.CreateAttribute(
                    "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, False
                ).Set(192)
                material = "Tray" if name == "tray" else "Steel" if part == "blade" else "Rosewood"
                collide(prim, materials[material])
            else:
                if normals is not None:
                    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
                    mesh.SetNormalsInterpolation("vertex")
                if uv is not None:
                    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
                    ).Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(finish(stage, part, color))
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
        ("Overview", [0.34, 1.74, 1.61], [0, 0.32, 1.10], 21),
        ("Profile", [0.92, 0.97, 1.21], [0, 0.39, 1.015], 22),
        ("Detail", [-0.055, 1.16, 1.54], [0.012, 0.45, 0.90], 26),
        ("Pickup", [0.29, 0.76, 1.06], [0.138, 0.39, 0.86], 26),
        ("Transfer", [0.07, 0.87, 0.968], [0, 0.422, 0.958], 31),
        ("Opposition", [0.14, 0.085, 0.862], [0.04, 0.428, 0.954], 24),
        ("Finish", [-0.23, 0.87, 1.32], [-0.157, 0.48, 0.855], 28),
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
                "position": Gf.Vec3d(-0.055, 1.16, 1.54),
                "target": Gf.Vec3d(0.012, 0.45, 0.90),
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
    parser.add_argument("tray", type=Path)
    objects = [list(knife()), list(tray(parser.parse_args().tray))]
    wood()
    build(True, objects)
    build(False, objects)
    scene()
