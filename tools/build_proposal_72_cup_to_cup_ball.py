"""Build the two open cup shells and loose golf ball from the upstream Objects folder."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from revobench.tabletop.verify_cup_to_cup import (
    BALL,
    BODIES,
    DESK,
    FLOOR,
    HEIGHT,
    INNER,
    INSIDE,
    MASSES,
    MODELS,
    OUTSIDE,
    RADIUS,
    RIM,
    SCALE,
    START,
    TASK,
)

ROOT = MODELS.parent
SCANS = (
    (
        "065-b_cups/google_16k",
        "69ddd5f6382342aa44dfad22d8afcddc6107f970aef9f107c9bfad4b7b3b5f6b",
        "73c826ea7e5a88820e6e9f7fbd2f6303ed04af78e324dbd2867fc4e19e156a30",
    ),
    (
        "065-a_cups/google_16k",
        "2fb9f42942543eddede387ce25400fd3c3efa9a15fa1d6ed6c76caa7fee9b3cb",
        "2ee658b32a85e85db2fa4ed4af4eeab53271a4b02ca96e35d442a209d99bc342",
    ),
    (
        "058_golf_ball",
        "3ad35c9f456a3cc1af204175ce92ca382587c7adb535aed9fe38f45a7e9e8693",
        "6d8a8a3562bf8efe2a3dda03c587e49ad58ac820aae66e9e84e7f0008fc5a5d0",
    ),
)


def scan(folder, i):
    source, geometry_hash, atlas_hash = SCANS[i]
    obj = folder / source / "textured.obj"
    atlas = (obj.parent / "texture_map.png").read_bytes()
    if (hashlib.sha256(obj.read_bytes()).hexdigest(), hashlib.sha256(atlas).hexdigest()) != (
        geometry_hash,
        atlas_hash,
    ):
        raise ValueError(f"Unexpected scan {source}")
    (ROOT / "textures" / f"{TASK}_{BODIES[i]}.png").write_bytes(atlas)
    model = trimesh.load(obj, process=False)
    points = model.vertices * 1000
    if i == 2:
        fit = least_squares(
            lambda p: np.linalg.norm(points - p[:3], axis=1) - p[3], np.r_[points.mean(0), 21]
        ).x
        points = (points - fit[:3]) * (RADIUS / fit[3])
    else:
        points -= (points.max(0) + points.min(0)) / 2
        points[:, 2] -= points[:, 2].min()
        points = Rotation.from_euler("z", [100, 0][i], degrees=True).apply(points) * SCALE[i]
    return model, points


def cup(i, scan_points):
    """Revolve the measured radial section in adjoining convex sectors.

    Preserve the scan's uneven lower bore as well as the taper. The inner
    lining and the grip surface meet within the wall. Only the base spans
    the axis. The rolled lip has its own section, clear of the fingers.
    """
    s = SCALE[i]
    r0, r1, foot = np.array([(25.32, 26.08, 22.0), (23.33, 24.00, 19.85)][i]) * s
    z0, z1 = 7.3 * s, HEIGHT[i] - 4.1 * s
    n = 32
    theta = np.arange(n + 1) * 2 * np.pi / n
    circle = np.column_stack((np.cos(theta), np.sin(theta)))

    def ring(section, unit):
        return np.vstack(
            [np.column_stack((unit * r, np.full(len(unit), z))) for r, z in section]
        )

    radius = np.linalg.norm(scan_points[:, :2], axis=1)
    # The orange scan has a raised, slightly asymmetric central relief.
    # Keep its measured high points in the convex base plate.
    top = FLOOR[i] if i == 0 else 11.86
    plate = ring(
        [(foot - s, 0), (foot, 0.9 * s), (foot, 5.65 * s), (r0, z0), (r0, top)],
        circle[:-1],
    )
    if i == 1:
        plate = np.vstack((plate, scan_points[(radius <= 20) & (scan_points[:, 2] > top)]))
    yield "floor", plate, INSIDE
    angle = np.arctan2(scan_points[:, 1], scan_points[:, 0]) % (2 * np.pi)
    h = scan_points[:, 2]
    out = r0 + (r1 - r0) * (h - z0) / (z1 - z0)
    inside = (h > 9.6 * s) & (radius > 14 * s) & (h < 37 * s) & (radius < out - 1.2 * s)
    for k in range(n):
        unit = circle[k : k + 2]
        skin = [(r0 - s, z0), (r0, z0), (r1, z1), (r1 - s, z1)]
        yield f"wall_{k:02}", ring(skin, unit), OUTSIDE
        body = [(r0 - s, z0), (r0 - 2 * s, z0), (r1 - s, z1), (INNER[i], z1)]
        extra = scan_points[inside & (angle >= theta[k]) & (angle < theta[k + 1])]
        yield f"lining_{k:02}", np.vstack((ring(body, unit), extra)), INSIDE
        lip = [
            (r1, z1),
            (INNER[i], z1),
            (INNER[i], HEIGHT[i] - 0.6 * s),
            (INNER[i] + s, HEIGHT[i]),
            (RIM[i] - s, HEIGHT[i]),
            (RIM[i], HEIGHT[i] - s),
            (RIM[i], z1 + 1.2 * s),
        ]
        yield f"rim_{k:02}", ring(lip, unit), INSIDE


def surface(stage, name, prim, uv):
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    ).Set(Vt.Vec2fArray.FromNumpy(uv.astype("f")))
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.44)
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
    if physical:
        mats = {
            m: physics_material(stage, path, *m[:2])
            for m, path in ((OUTSIDE, "/Grip"), (INSIDE, "/Lining"), (BALL, "/Golf"))
        }
    for i, (name, (model, points)) in enumerate(zip(BODIES, items, strict=True)):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        xyz = Gf.Vec3d(*(DESK + START[i] * 0.001))
        if not physical:
            obj.AddTransformOp().Set(Gf.Matrix4d().SetTranslate(xyz))
            visual = mesh(stage, path + "/scan", points, model.faces)
            surface(stage, name, visual, model.visual.uv)
            continue
        obj.AddTranslateOp().Set(xyz)
        obj.AddOrientOp().Set(Gf.Quatf(1))
        prim = obj.GetPrim()
        body = UsdPhysics.RigidBodyAPI.Apply(prim)
        body.CreateRigidBodyEnabledAttr(True)
        body.CreateKinematicEnabledAttr(False)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(MASSES[i])
        physx(prim, "RigidBody", "sleepThreshold", 0.0)
        physx(prim, "ContactReport", "threshold", 0.0)
        parts = cup(i, points) if i < 2 else [("scan", points, BALL)]
        for key, cloud, friction in parts:
            if i == 2:
                # Analytic contact on the fitted sphere preserves its rolling radius.
                ball = UsdGeom.Sphere.Define(stage, path + "/sphere")
                ball.CreateRadiusAttr(RADIUS * 0.001)
                shape = ball.GetPrim()
            else:
                hull = ConvexHull(cloud)
                faces = hull.simplices.copy()
                a, b, c = cloud[faces].transpose(1, 0, 2)
                flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
                faces[flip] = faces[flip, ::-1]
                shape = mesh(stage, path + "/" + key, cloud, faces)
                UsdPhysics.MeshCollisionAPI.Apply(shape).CreateApproximationAttr("convexHull")
            UsdPhysics.CollisionAPI.Apply(shape).CreateCollisionEnabledAttr(True)
            physx(shape, "Collision", "contactOffset", 0.00025)
            physx(shape, "Collision", "restOffset", 0.0)
            UsdShade.MaterialBindingAPI.Apply(shape).Bind(
                mats[friction], materialPurpose="physics"
            )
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
        ("Overview", [0.32, 1.95, 1.72], [0, 0.32, 1.11], 22),
        ("Detail", [0.08, 1.34, 1.44], [0, 0.48, 0.95], 24),
        ("Profile", [-0.88, 1.14, 1.22], [0, 0.45, 0.99], 26),
        ("Pour", [0.32, 0.86, 1.26], [0.025, 0.48, 1.04], 33),
        ("Finish", [0.01, 0.56, 1.55], [0, 0.48, 0.88], 25),
    ]
    for name, eye, look, lens in views:
        cam = UsdGeom.Camera.Define(stage, "/World/" + name)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(lens)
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
    folder = parser.parse_args().objects
    items = [scan(folder, i) for i in range(3)]
    build(items, True)
    build(items, False)
    scene()
