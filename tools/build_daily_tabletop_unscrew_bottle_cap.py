"""Build a sports bottle with three interrupted right-handed threads.

Dimensions are in mm. The outline follows 080_bottle/01_bottle/01 (new-3
body, new-2 shoulder, new-1 neck and original-2 cap). The mouth is widened
for a sports closure. Each visible solid is also one PhysX convex hull.
"""

import numpy as np
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

from revobench.tabletop.verify_unscrew import (
    BODIES,
    CAP_BASE,
    CAP_RADIUS,
    GRIP,
    LUG_BOTTOM,
    LUG_HALF,
    LUG_HEIGHT,
    MASSES,
    MODELS,
    MOUTH,
    ORIGIN,
    PLAY,
    RADIUS,
    RAIL_HEIGHT,
    RISE,
    TASK,
    THREAD,
    TRACK_END,
)

ROOT = MODELS.parent
COLORS = {
    "Porcelain": (0.80, 0.90, 0.94),
    "Teal": (0.018, 0.35, 0.42),
    "Ice": (0.30, 0.75, 0.78),
    "Cobalt": (0.009, 0.095, 0.68),
    "Blue": (0.016, 0.19, 0.90),
}


def polar(r, angle, z):
    a = np.deg2rad(angle)
    return [r * np.cos(a), r * np.sin(a), z]


def solid(*rings):
    return [polar(r, a, z) for z, r in rings for a in np.arange(48) * 7.5]


def arc(start, end, inner, outer, z, height, slope=0, offset=0):
    return [
        polar(r, a + offset, z + h + slope * a)
        for a in (start, end)
        for r in (inner, outer)
        for h in (0, height)
    ]


def bottle():
    yield "foot", "Teal", solid((0, 27.8), (1.6, 30.2), (4, RADIUS), (19, RADIUS))
    yield "trim", "Ice", solid((19, RADIUS), (23, RADIUS))
    yield "barrel", "Porcelain", solid((23, RADIUS), (137, RADIUS))
    yield "stripe", "Ice", solid((137, RADIUS), (140, RADIUS))
    yield "band", "Teal", solid((140, RADIUS), (146, RADIUS))
    yield (
        "shoulder",
        "Porcelain",
        solid((146, RADIUS), (151, 31.3), (155, 30.3), (160, 27.5), (168, 17)),
    )
    yield "throat", "Porcelain", solid((168, 17), (173, 13.45))
    for i in range(24):
        yield f"neck_{i}", "Porcelain", arc(i * 15, (i + 1) * 15, 11.5, 13.45, 173, MOUTH - 173)
    # Each lug runs between two rising faces. A short back stop closes the
    # clockwise end, leaving 67 degrees of clear neck after each track.
    z = CAP_BASE + LUG_BOTTOM
    for i in range(3):
        for j, a in enumerate(np.arange(-9, TRACK_END, 9)):
            for key, lower in (("lower", z - RAIL_HEIGHT - 0.15), ("upper", z + LUG_HEIGHT + PLAY)):
                yield (
                    f"{key}_{i}_{j}",
                    "Porcelain",
                    arc(a, a + 9, 13.3, 16.15, lower, RAIL_HEIGHT, RISE, 120 * i),
                )
        yield f"stop_{i}", "Porcelain", arc(-17, -9, 13.3, 16.15, z - 2, 5, 0, 120 * i)


def cap():
    inner = 17.2
    for i in range(32):
        a = i * 11.25
        points = arc(a - 5.625, a + 5.625, inner, 19.5, 0, 22.5)
        points += [polar(CAP_RADIUS, a + d, z) for d in (-1.6, 1.6) for z in (1, 21.5)]
        yield f"knurl_{i}", "Blue" if i == 0 else "Cobalt", points
    yield "crown", "Blue", solid((22.5, 19.5), (23.8, 19.5), (25, 18.3))
    for i in range(3):
        yield (
            f"lug_{i}",
            "Cobalt",
            arc(-LUG_HALF, LUG_HALF, 14.35, 17.3, LUG_BOTTOM, LUG_HEIGHT, RISE, 120 * i),
        )


def convex(points):
    points = np.asarray(points)
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
    faces[flip] = faces[flip, ::-1]
    return points, faces


def finish(stage, name, color):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.32)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def sleeve(stage):
    """Cylindrical print directly on the grip surface, with no extra shell."""
    y, x = np.mgrid[0:1024, 0:2048]
    u = 2 * np.pi * (x / 2048 - 0.5)
    z = 114 * (1 - y / 1024)
    art = np.full((*x.shape, 3), (232, 241, 246), dtype=np.uint8)
    for h, a, b, color in [
        (21, 9, 0.4, (188, 230, 229)),
        (15, 8, 1.3, (110, 208, 210)),
        (8, 6, 2.3, (15, 155, 173)),
    ]:
        art[z < h + a * np.cos(2 * u + b) + 2 * np.sin(3 * u)] = color
    # A small droplet and two water lines on each side of the bottle.
    dx = RADIUS * ((u + np.pi / 2) % np.pi - np.pi / 2)
    dz = z - 76
    drop = (dx**2 + dz**2 < 9**2) | ((dz > 0) & (dz < 17 - abs(dx) * 1.6))
    art[drop] = (5, 129, 160)
    art[drop & (dz < -1 + 1.8 * np.sin(dx / 3))] = (47, 186, 195)
    for z0, half in [(61, 12), (57, 8)]:
        art[(abs(z - z0 - np.sin(dx / 4)) < 0.9) & (abs(dx) < half)] = (5, 129, 160)
    Image.fromarray(art).save(ROOT / "textures" / f"{TASK}.png")
    path = "/World/Looks/Sleeve"
    mat = finish(stage, "Sleeve", COLORS["Porcelain"])
    shader = UsdShade.Shader.Get(stage, path + "/Surface")
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Color")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"../textures/{TASK}.png"))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
    return mat


def print_uv(prim, points, faces):
    x, y, z = points[faces].transpose(2, 0, 1)
    u = (np.arctan2(y, x) - np.pi / 6) / (2 * np.pi) + 0.5
    u = u[:, :1] + ((u - u[:, :1] + 0.5) % 1 - 0.5)
    uv = np.stack((u, (z - 23) / 114), axis=2).reshape(-1, 2)
    st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    st.Set(Vt.Vec2fArray.FromNumpy(uv.astype("f")))


def build(physics):
    stage = layer()
    if physics:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        grip = physics_material(stage, "/Grip", *GRIP)
        thread = physics_material(stage, "/Thread", *THREAD)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        finishes = {k: finish(stage, k, v) for k, v in COLORS.items()}
        finishes["Sleeve"] = sleeve(stage)
    base = ("" if physics else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for i, (name, parts) in enumerate(zip(BODIES, (bottle(), cap()), strict=True)):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        pos = Gf.Vec3d(*(ORIGIN + [0, 0, (i * (CAP_BASE + 0.03) + 0.05) * 0.001]))
        if physics:
            obj.AddTranslateOp().Set(pos)
            body = obj.GetPrim()
            rb = UsdPhysics.RigidBodyAPI.Apply(body)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(body).CreateMassAttr(MASSES[i])
            physx(body, "RigidBody", "sleepThreshold", 0.0)
            physx(body, "ContactReport", "threshold", 0.0)
        else:
            obj.AddTransformOp().Set(Gf.Matrix4d(1).SetTranslateOnly(pos))
        for key, color, points in parts:
            points, faces = convex(points)
            prim = mesh(stage, path + "/" + key, points, faces)
            if physics:
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
                physx(prim, "Collision", "contactOffset", 0.00025)
                physx(prim, "Collision", "restOffset", 0.0)
                smooth = key.startswith(("neck_", "lower_", "upper_", "stop_", "lug_", "crown"))
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    thread if smooth else grip, materialPurpose="physics"
                )
            else:
                if key == "barrel":
                    print_uv(prim, points, faces)
                    color = "Sleeve"
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(finishes[color])
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    if physics:
        out.GetPrimAtPath("/Table").referenceList.explicitItems = [
            Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
        ]
    out.Export(str(MODELS / (TASK + ("_physics" if physics else "") + ".usdc")))


def scene():
    stage = layer()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    cameras = [
        ("Detail", (0.755, 0.923, 1.225), (0.093, 0.46, 0.991), 26),
        ("Overview", (-0.48, 1.82, 1.66), (0.05, 0.36, 1.10), 23),
        ("Profile", (0.85, 0.82, 1.13), (0.065, 0.46, 0.994), 30),
        ("Threads", (0.296, 0.61, 1.073), (0.035, 0.46, 1.043), 32),
        ("Landing", (-0.07, 0.94, 1.12), (0.110, 0.46, 0.921), 28),
    ]
    for name, eye, focus, focal in cameras:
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
                "position": Gf.Vec3d(*cameras[0][1]),
                "target": Gf.Vec3d(*cameras[0][2]),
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
    build(True)
    build(False)
    scene()
