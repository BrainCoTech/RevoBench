"""Build the apple setting from the upstream Objects directory. Dimensions in mm."""

import argparse
import hashlib
import itertools
import shutil
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

from revobench.tabletop.verify_apple import (
    BODIES,
    FRICTION,
    MASSES,
    MODELS,
    ORIGIN,
    START,
    TASK,
    TOOLS,
    YAW,
)

ROOT = MODELS.parent
SCANS = {
    "apple": (
        "013_apple",
        1000.0,
        "816edf421ba6341d3d1d0e4c6082f90c4bb6e044b51e5b741169d8f00cc08228",
    ),
    "plate": (
        "029_plate",
        918.0,
        "bbf0a5d5ff0b2c2c19207246cb47dc253f14903e443477173c08ec3a0feb2502",
    ),
}
TEXTURES = {
    "plate": "proposal_38_two_bottles_one_grasp_plate.png",
    "apple": TASK + "_apple.png",
}


def scan(objects, name):
    folder, scale, digest = SCANS[name]
    path = objects / folder / "textured.obj"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected scan for " + name)
    model = trimesh.load(path, process=False)
    points = model.vertices * scale
    points -= (points.min(0) + points.max(0)) / 2
    faces = model.faces
    if name == "apple":
        shutil.copyfile(
            path.with_name("texture_map.png"), ROOT / "textures" / TEXTURES[name]
        )
        # Preserve the lobes at the foot instead of flattening them into
        # a single coarse convex approximation of the entire fruit.
        centers = points[faces].mean(1)
        angles = np.arctan2(centers[:, 1], centers[:, 0]) % (2 * np.pi)
        groups = np.floor(angles * 5 / np.pi).astype(int)
        for i in np.unique(groups):
            ids, local = np.unique(faces[groups == i].ravel(), return_inverse=True)
            yield (
                "skin",
                points[ids],
                local.reshape(-1, 3),
                model.visual.uv[ids],
                model.vertex_normals[ids],
            )
        return

    # The shared dish texture is already packaged with the bottle setting.
    # Split original triangles around the foot, floor, wall and lip. The
    # sectors have independent convex hulls, so the well stays open.
    points[:, 2] -= points[:, 2].min()
    centers = points[faces].mean(1)
    radius = np.linalg.norm(centers[:, :2], axis=1)
    azimuth = np.arctan2(centers[:, 1], centers[:, 0]) % (2 * np.pi)
    band = np.searchsorted([26, 69, 81, 93], radius)
    sector = np.floor(8 * azimuth / np.pi).astype(int)
    groups = np.where(band == 0, 0, 1 + 16 * (band - 1) + sector)
    for i in np.unique(groups):
        ids, local = np.unique(faces[groups == i].ravel(), return_inverse=True)
        yield (
            "dish",
            points[ids],
            local.reshape(-1, 3),
            model.visual.uv[ids],
            model.vertex_normals[ids],
        )


def piece(vertices, material="steel"):
    points = np.array(vertices)
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    reverse = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
    faces[reverse] = faces[reverse, ::-1]
    return material, points, faces, None, None


def utensil(name):
    # Soft-touch silicone barrel with a rounded butt, tapered shoulders
    # and stainless ferrule. The long central section is the grasp surface.
    angle = (np.arange(16) + 0.5) * np.pi / 8

    def ring(x, radius):
        def rounded(v):
            return np.sign(v) * abs(v) ** 0.62

        return [
            (x, radius * rounded(np.cos(t)), radius * rounded(np.sin(t))) for t in angle
        ]

    profile = [
        (-70, 5.5),
        (-69, 8),
        (-67, 9.6),
        (-64, 10),
        (55, 10),
        (58, 9.9),
        (61, 8.8),
        (64, 7),
        (66, 6),
    ]
    for lo, hi in itertools.pairwise(profile):
        yield piece(ring(*lo) + ring(*hi), "grip" if lo[0] < 58 else "steel")

    def section(x, z, width, thickness):
        return [
            (x, y, z + dz) for y in (-width, width) for dz in (-thickness, thickness)
        ]

    if name == "spatula":
        # A flared, slightly cranked turner blade with a tapered leading edge.
        neck = [
            (66, 0, 5, 2),
            (75, 2.5, 5, 1.7),
            (86, 4, 8, 1.3),
            (95, 3.0, 24, 1.2),
            (104, 1.0, 31, 1.05),
            (132, -6, 34, 0.9),
            (145.5, -9.2, 32, 0.58),
            (147, -9.35, 29, 0.45),
        ]
        for a, b in itertools.pairwise(neck):
            yield piece(section(*a) + section(*b))
        return

    # Form the serving spoon from adjacent curved transverse strips. Both
    # surfaces of the bowl, including its narrowing nose, are physical.
    neck = [(66, 0, 5, 2), (76, 5, 4, 1.7), (86, 9, 7, 1.1)]
    for a, b in itertools.pairwise(neck):
        yield piece(section(*a) + section(*b))
    bowl = [
        (86, 9, 7),
        (91, 4, 16),
        (98, -1, 23),
        (108, -5.5, 29),
        (119, -8, 32),
        (129, -9, 31),
        (140, -8.6, 27),
    ]
    for a, b in itertools.pairwise(bowl):
        for u, v in itertools.pairwise(np.linspace(-1, 1, 7)):
            yield piece(
                [
                    (x, t * w, z + (t * w) ** 2 / 82 + dz)
                    for x, z, w in (a, b)
                    for t in (u, v)
                    for dz in (-0.8, 0.8)
                ]
            )

    for u, v in itertools.pairwise(np.linspace(-1, 1, 7)):
        yield piece(
            [
                (x, t * w, z + (t * w) ** 2 / 82 + dz)
                for t in (u, v)
                for x, z, w in ((140, -8.6, 27), (152 - 9 * t * t, -7.9, 19))
                for dz in (-1.35, 1.35)
            ]
        )


def surface(stage, key):
    path = "/World/Looks/" + key
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
        {"plate": 0.34, "apple": 0.43, "steel": 0.27}.get(key, 0.54)
    )
    color = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if key in SCANS:
        reader = UsdShade.Shader.Define(stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Color")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath("../textures/" + TEXTURES[key])
        )
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        color.ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        color.Set(
            {
                "steel": (0.59, 0.64, 0.68),
                "spoon": (0.016, 0.19, 0.20),
                "spatula": (0.72, 0.225, 0.04),
            }[key]
        )
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(
            0.74 if key == "steel" else 0
        )
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def build(items, physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(
            str(MODELS / "stack_blocks_physics.usdc"), "/Table"
        )
        physx(table, "ContactReport", "threshold", 0.0)
        mats = {k: physics_material(stage, "/" + k, *v) for k, v in FRICTION.items()}
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        mats = {k: surface(stage, k) for k in (*BODIES, "steel")}
    base = ("" if physical else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for name, mass, center, yaw in zip(BODIES, MASSES, START, YAW, strict=True):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        obj.AddTranslateOp().Set(Gf.Vec3d(*(ORIGIN + np.array(center) * 0.001)))
        angle = np.deg2rad(yaw / 2)
        quat = Gf.Quatd(float(np.cos(angle)), 0, 0, float(np.sin(angle)))
        if physical:
            obj.AddOrientOp().Set(Gf.Quatf(quat))
        else:
            obj.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(quat)
        if physical:
            body = obj.GetPrim()
            rb = UsdPhysics.RigidBodyAPI.Apply(body)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(body).CreateMassAttr(mass)
            physx(body, "RigidBody", "sleepThreshold", 0.0)
            physx(body, "ContactReport", "threshold", 0.0)
        for i, (key, points, faces, uv, normals) in enumerate(items[name]):
            prim = mesh(stage, path + f"/{key}_{i:02}", points, faces)
            bind = UsdShade.MaterialBindingAPI.Apply(prim)
            if physical:
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
                    "convexHull"
                )
                if name == "apple":
                    prim.AddAppliedSchema("PhysxConvexHullCollisionAPI")
                    prim.CreateAttribute(
                        "physxConvexHullCollision:hullVertexLimit",
                        Sdf.ValueTypeNames.Int,
                        False,
                    ).Set(255)
                physx(prim, "Collision", "contactOffset", 0.00025)
                physx(prim, "Collision", "restOffset", 0.0)
                bind.Bind(mats[key], materialPurpose="physics")
                continue
            if uv is not None:
                shape = UsdGeom.Mesh(prim)
                shape.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype("f")))
                shape.SetNormalsInterpolation("vertex")
                st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
                )
                st.Set(Vt.Vec2fArray.FromNumpy(np.array(uv, dtype="f")))
            bind.Bind(mats["steel" if key == "steel" else name])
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
    for name, eye, look, focal in [
        ("Overview", (0.46, 1.78, 1.72), (0.0, 0.45, 1.055), 21),
        ("Detail", (-0.18, 1.31, 1.48), (0, 0.515, 0.928), 28),
        ("Profile", (0.79, 0.94, 1.19), (0, 0.48, 0.997), 26),
        ("Cradle", (0.05, 1.02, 1.045), (0, 0.56, 0.92), 37),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + name)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        cam.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {
                "position": Gf.Vec3d(-0.18, 1.31, 1.48),
                "target": Gf.Vec3d(0, 0.515, 0.928),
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
    items = {k: list(utensil(k) if k in TOOLS else scan(folder, k)) for k in BODIES}
    build(items, True)
    build(items, False)
    scene()
