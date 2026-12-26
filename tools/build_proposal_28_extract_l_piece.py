"""Build the two USD layers from the upstream Objects directory and a milled L.

Run with PYTHONPATH=src and supply the folder containing 155_book and 214_tea-box.
All geometry calculations before USD export are in millimetres.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from revobench.tabletop.verify_l_piece import (
    BASIS,
    BODIES,
    HALF_SIZE,
    MASSES,
    MODELS,
    ORIGIN,
    START,
    TARGET,
    TASK,
    YAW,
)

ROOT = MODELS.parent
SCANS = {
    "book": (
        "155_book/base1.glb",
        74.0,
        "8b96c038ecece30d00c35692a43ce7e4256fb2b5531b1e6eefea00e53301dd85",
    ),
    "tea_box": (
        "214_tea-box/base5.glb",
        58.0,
        "3197a01ec7e39b00e47e2d0dbaaf5d4c306ff50290016aef3f0e7bb0f4276705",
    ),
}


def scan(folder, name):
    source, scale, digest = SCANS[name]
    path = folder / source
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected scan for {name}")
    model = trimesh.load(path, process=False).to_geometry()
    # glTF Y-up to Z-up, then face one corner of each real object into the gap.
    rotation = Rotation.from_euler("xz", [90, 45], degrees=True)
    p = rotation.apply(model.vertices) * scale
    p -= (p.min(0) + p.max(0)) / 2
    p[:, 2] -= p[:, 2].min()
    sign = 1 if name == "tea_box" else -1
    tip = p[np.argmin(sign * p[:, 1])]
    center = np.array([-tip[0], (53 if sign > 0 else -34) - tip[1], 0.25])
    model.visual.material.baseColorTexture.save(ROOT / "textures" / f"{TASK}_{name}.png")
    return center, [("mesh", p, model.faces, model.visual.uv)]


def timber():
    """Continuous grain coordinates across both arms, exposed end grain and roundovers."""
    y, x = np.mgrid[0:1200, 0:1536] / 10
    rng = np.random.default_rng(34)
    warp = 2.6 * np.sin(x / 36 + y / 15) + 0.38 * np.sin(x / 15 + y / 3.5)
    warp += 0.14 * np.sin(x / 5.8 - y / 9) + 0.06 * np.sin(x / 3 + y)
    u = y + warp + 0.06 * x
    # Arc the growth rings around the pith and vary the width of latewood.
    r = np.hypot(u - 30, 21 + x * 0.095)
    radii = np.cumsum(rng.uniform(1.1, 4.8, 55))
    phase = np.interp(r, radii, np.arange(len(radii))) * (2 * np.pi)
    grain = 6 * np.cos(phase) - 21 * np.maximum(0, np.sin(phase)) ** 10
    for scale, strength in [(3, 8), (0.6, 5), (0.17, 6)]:
        samples = np.arange(-10, 150, scale)
        grain += strength * np.interp(u, samples, rng.normal(size=len(samples)))
    grain += 4 * np.sin(12 * u + np.sin(x / 13)) + rng.normal(0, 4, u.shape)
    rgb = [187, 111, 56] + grain[..., None] * [1.0, 0.86, 0.65]
    Image.fromarray(rgb.clip(0, 255).astype("uint8")).save(
        ROOT / "textures" / f"{TASK}_l_piece.png"
    )


def section(z, inset, short):
    # Split on the mitre between the inside corner (30,-15) and (60,15).
    # Both legs share the exact cut even where the outside corner is rounded.
    pts = [(30 + inset, -15 + inset, z)]
    corners = (
        [(33, -77, 180, 270), (57, -77, 270, 360), (57, 12, 0, 45)]
        if short
        else [(57, 12, 45, 90), (-57, 12, 90, 180), (-57, -12, 180, 270)]
    )
    for x, y, a, b in corners:
        for t in np.deg2rad(np.linspace(a, b, 1 + (b - a) // 22)):
            pts.append((x + (3 - inset) * np.cos(t), y + (3 - inset) * np.sin(t), z))
    return pts


def wood():
    # 2 mm edge roundovers and 3 mm in-plane radii. Split at the lower tangent
    # to keep tabletop friction off the vertical grasping surfaces.
    arc = [(2 - 2 * np.sin(t), 2 - 2 * np.cos(t)) for t in np.linspace(0, np.pi / 2, 4)]
    for short, leg in enumerate(("arm", "foot")):
        for suffix, rings in [("sole", arc), ("grip", [(2, 0)] + [(26 - z, d) for z, d in arc])]:
            points = np.array([p for z, d in rings for p in section(z, d, short)])
            hull = ConvexHull(points)
            faces = hull.simplices.copy()
            a, b, c = points[faces].transpose(1, 0, 2)
            backwards = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
            faces[backwards] = faces[backwards, ::-1]
            x, y, z = points.T
            uv = np.column_stack(((x + 70 + z * 0.24) / 153.6, (y + 92 + (z - 13) * 0.62) / 120))
            yield f"{leg}_{suffix}", points, faces, uv


def surface(stage, name):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
        0.48 if name == "l_piece" else 0.62
    )
    color = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if name == "inlay":
        color.Set(Gf.Vec3f(0.016, 0.29, 0.25))
    else:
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
        color.ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def physics_material(stage, path, static, dynamic):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static)
    api.CreateDynamicFrictionAttr(dynamic)
    api.CreateRestitutionAttr(0)
    return mat


def mesh(stage, path, points, faces):
    item = UsdGeom.Mesh.Define(stage, path)
    item.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((points * 0.001).astype("f")))
    item.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 3))
    item.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype("i")))
    item.CreateSubdivisionSchemeAttr("none")
    return item.GetPrim()


def target(stage):
    # One planar visual outline. No prim in the contact layer.
    points = []
    for d in (0, 2.4):
        for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            xy = TARGET + np.array([i, j]) * (np.array(HALF_SIZE) + d)
            points.append(ORIGIN * 1000 + BASIS @ [*xy, 0.16])
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([(i, i + 4, j + 4), (i, j + 4, j)])
    prim = mesh(stage, "/World/Target", np.array(points), np.array(faces))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(surface(stage, "inlay"))


def build(items, physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        grip = physics_material(stage, "/Grip", 0.95, 0.85)
        smooth = physics_material(stage, "/Smooth", 0.32, 0.28)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        target(stage)
    base = ("" if physical else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for name, mass in zip(BODIES, MASSES, strict=True):
        center, pieces = items[name]
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        origin = Gf.Vec3d(*(ORIGIN + BASIS @ center * 0.001))
        angle = np.deg2rad(YAW / 2)
        if physical:
            obj.AddTranslateOp().Set(origin)
            obj.AddOrientOp().Set(Gf.Quatf(float(np.cos(angle)), 0, 0, float(np.sin(angle))))
            prim = obj.GetPrim()
            rb = UsdPhysics.RigidBodyAPI.Apply(prim)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
            physx(prim, "RigidBody", "sleepThreshold", 0.0)
            physx(prim, "ContactReport", "threshold", 0.0)
        else:
            matrix = Gf.Matrix4d(1).SetRotate(Gf.Matrix3d(BASIS.T.tolist()))
            obj.AddTransformOp().Set(matrix.SetTranslateOnly(origin))
            mat = surface(stage, name)
        for key, points, faces, uv in pieces:
            prim = mesh(stage, path + "/" + key, points, faces)
            if physical:
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
                    "convexDecomposition" if name in SCANS else "convexHull"
                )
                if name in SCANS:
                    prim.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
                    for key_name, value in [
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
                            "physxConvexDecompositionCollision:" + key_name,
                            types[type(value)],
                            False,
                        ).Set(value)
                physx(prim, "Collision", "contactOffset", 0.00025)
                physx(prim, "Collision", "restOffset", 0.0)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    grip if key.endswith("grip") else smooth, materialPurpose="physics"
                )
            else:
                st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
                )
                st.Set(Vt.Vec2fArray.FromNumpy(np.array(uv, dtype="f")))
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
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
        ("Detail", (0.12, 0.89, 1.58), (0.13, 0.49, 0.855), 30),
        ("Profile", (-0.48, 0.57, 1.04), (0.105, 0.49, 0.882), 36),
        ("Throat", (-0.19, 0.29, 1.13), (0.123, 0.485, 0.885), 31),
        ("Heel", (0.52, 0.50, 1.07), (0.135, 0.49, 0.872), 29),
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
                "position": Gf.Vec3d(0.12, 0.89, 1.58),
                "target": Gf.Vec3d(0.13, 0.49, 0.855),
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
    items = {name: scan(folder, name) for name in SCANS}
    timber()
    items["l_piece"] = (np.array([*START, 0.22]), list(wood()))
    build(items, True)
    build(items, False)
    scene()
