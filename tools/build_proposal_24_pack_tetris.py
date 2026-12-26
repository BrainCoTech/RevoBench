"""Rebuild the tray and its matching convex meshes. Run with PYTHONPATH=src."""

from pathlib import Path

import numpy as np
from build_precision_weighing import layer, physx
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

from revobench.tabletop.verify_tetris import (
    BASE,
    BODIES,
    CELLS,
    HALF,
    HEIGHT,
    MASSES,
    ORIGIN,
    PITCH,
    START,
    TARGET,
    TASK,
    blanks,
)

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
MODELS = ROOT / "models"


# Albedo atlas in sRGB. Each paint band retains the long pores of the wood.
STAIN = {
    "zig": (200, 92, 65),
    "tee": (229, 167, 66),
    "ell": (65, 146, 137),
    "bar": (71, 121, 162),
}
ATLAS = TASK + "_wood.png"


def grain(shape, tint, strength, seed):
    from scipy.ndimage import gaussian_filter

    y, x = np.indices(shape, dtype=float)
    rng = np.random.default_rng(seed)

    def noise(length, width):
        v = gaussian_filter(rng.normal(size=shape), (width, length))
        return v / v.std()

    flow = y + 8 * np.sin(x * 0.008 + y * 0.004) + 3.5 * noise(75, 30)
    rings = 0.6 * np.sin(flow * 0.21) - np.maximum(np.cos(flow * 0.31), 0) ** 7
    pores = np.maximum(noise(7, 0.5) - 1.0, 0)
    grain = 0.085 * noise(32, 2) + 0.08 * rings + 0.052 * noise(11, 0.55) - 0.12 * pores
    return (1 + strength * grain[:, :, None]) * np.array(tint)


def atlas():
    from PIL import Image

    # 4 texels/mm across a 320 mm board. Print the registration marks into
    # the floor itself, with no extra faces in either USD or the MT surface.
    board = grain((1280, 1280), (173, 126, 88), 0.83, 44)
    y, x = (np.indices(board.shape[:2]) + 0.5 - 640) / 4
    y = -y
    ivory = (247, 221, 177)

    def ink(mask, color, alpha):
        board[mask] = (1 - alpha) * board[mask] + alpha * np.asarray(color)

    border = np.minimum(HALF[0] - abs(x), HALF[1] - abs(y))
    ink(abs(border - 5) < 0.55, ivory, 0.78)
    ink(abs(border - 7) < 0.28, (88, 50, 31), 0.7)
    pin = np.hypot(abs(x) - HALF[0] + 12, abs(y) - HALF[1] + 12)
    ink(pin < 2.4, (81, 52, 35), 0.82)
    ink(pin < 1.65, ivory, 0.88)
    for name, (cx, cy) in TARGET.items():
        union = np.full_like(x, np.inf)
        for u, v, w, d in blanks(name):
            dx = np.abs(x - cx * PITCH - u) - w / 2 + 3
            dy = np.abs(y - cy * PITCH - v) - d / 2 + 3
            sdf = np.hypot(dx.clip(0), dy.clip(0)) + np.minimum(np.maximum(dx, dy), 0) - 3
            union = np.minimum(union, sdf)
        ink(union < 0, STAIN[name], 0.30)
        ink(abs(union) < 1.2, (85, 52, 34), 0.8)
        ink(abs(union) < 0.72, ivory, 0.94)
        for u, v in CELLS[name]:
            dot = np.hypot(x - (cx + u) * PITCH, y - (cy + v) * PITCH)
            ink(dot < 2, ivory, 0.75)
    rails = grain((256, 1280), (117, 73, 48), 1.05, 7)
    pieces = [grain((448, 1280), c, 0.58, i + 81) for i, c in enumerate(STAIN.values())]
    pixels = np.vstack([board, rails, *pieces])
    Image.fromarray(np.uint8(np.clip(pixels, 0, 255))).save(ROOT / "textures" / ATLAS)


def finish(stage):
    material = UsdShade.Material.Define(stage, "/World/Wood")
    reader = UsdShade.Shader.Define(stage, "/World/Wood/coords")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    texture = UsdShade.Shader.Define(stage, "/World/Wood/color")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("../textures/" + ATLAS))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    )
    surface = UsdShade.Shader.Define(stage, "/World/Wood/satin")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.54)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )
    material.CreateSurfaceOutput().ConnectToSource(
        surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    )
    return material


def map_wood(mesh, material, name, part, p, f, center):
    tri = p[f]
    a, b, c = tri.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    # Box projection of the very same facets used to cook each convex hull.
    if part.startswith("end"):
        tri, normal, center = (
            tri[:, :, [1, 0, 2]],
            normal[:, [1, 0, 2]],
            np.asarray(center)[[1, 0, 2]],
        )
    x, y, z = tri.transpose(2, 0, 1)
    u, v = x.copy(), y.copy()
    side = np.argmax(abs(normal), axis=1)
    v[side != 2] = z[side != 2]
    u[side == 0] = y[side == 0] - center[1]
    if part == "floor":
        row = 640
    elif name == "frame":
        v[side == 2] -= center[1]
        row = 1408
    else:
        v += 14
        v[side != 2] -= 18
        u += (list(STAIN).index(name) - 2) * 25
        row = 1760 + list(STAIN).index(name) * 448
    uv = np.stack(((u * 4 + 640) / 1280, 1 - (row - v * 4) / 3328), axis=-1)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    st.Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1, 2).astype("f")))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def components(name):
    if name == "frame":
        x, y = HALF
        yield "floor", (0, 0, BASE / 2), (2 * x + 24, 2 * y + 24, BASE), 1.3
        for i, sign in enumerate((-1, 1)):
            yield f"rail{i}", (0, sign * (y + 6), BASE + 8), (2 * x + 24, 12, 16), 1.4
            yield f"end{i}", (sign * (x + 6), 0, BASE + 8), (12, 2 * y, 16), 1.4
    else:
        for i, (x, y, w, d) in enumerate(blanks(name)):
            yield f"block{i}", (x, y, HEIGHT / 2), (w, d, HEIGHT), 1.6


def rounded(center, size, radius):
    # A rounded rectangle at each height gives the end grain a soft arris.
    points = []
    for sign, angle in ((-1, -90), (-1, 0), (1, 0), (1, 90)):
        z = sign * (size[2] / 2 - radius) + radius * np.sin(np.deg2rad(angle))
        for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for t in np.linspace(k, k + 1, 3) * np.pi / 2:
                r = radius * np.cos(np.deg2rad(angle))
                points.append(
                    (
                        sx * (size[0] / 2 - radius) + r * np.cos(t),
                        sy * (size[1] / 2 - radius) + r * np.sin(t),
                        z,
                    )
                )
    p = np.unique(np.round(points, 6), axis=0) + center
    h = ConvexHull(p)
    faces = h.simplices.copy()
    a, b, c = p[faces].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * h.equations[:, :3]).sum(1) < 0
    faces[flip] = faces[flip, ::-1]
    return p, faces


def friction(stage, name, static, dynamic):
    m = UsdShade.Material.Define(stage, "/" + name)
    api = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    api.CreateStaticFrictionAttr(static)
    api.CreateDynamicFrictionAttr(dynamic)
    api.CreateRestitutionAttr(0)
    if name == "Walnut":
        m.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
        m.GetPrim().CreateAttribute(
            "physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token, custom=False
        ).Set("min")
    return m


def build(physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        walnut = friction(stage, "Walnut", 0.34, 0.29)
        paint = friction(stage, "Stain", 0.95, 0.90)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        wood = finish(stage)
    prefix = "" if physical else "/World"
    UsdGeom.Xform.Define(stage, prefix + "/Objects")
    for name in BODIES:
        path = prefix + "/Objects/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        x, y, yaw = START.get(name, (0, 0, 0))
        pos = Gf.Vec3d(*(ORIGIN + np.array([x, y, 0.2]) / 1000))
        t = np.deg2rad(yaw / 2)
        quat = Gf.Quatf(float(np.cos(t)), 0, 0, float(np.sin(t)))
        if physical:
            obj.AddTranslateOp().Set(pos)
            obj.AddOrientOp().Set(quat)
            prim = obj.GetPrim()
            api = UsdPhysics.RigidBodyAPI.Apply(prim)
            api.CreateRigidBodyEnabledAttr(True)
            api.CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(MASSES[name])
            physx(prim, "RigidBody", "sleepThreshold", 0.0)
            physx(prim, "ContactReport", "threshold", 0.0)
        else:
            obj.AddTransformOp().Set(
                Gf.Matrix4d().SetRotate(Gf.Rotation(quat)).SetTranslateOnly(pos)
            )
        for part, center, size, r in components(name):
            p, f = rounded(center, size, r)
            mesh = UsdGeom.Mesh.Define(stage, path + "/" + part)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((p / 1000).astype("f")))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(f), 3))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel().astype("i")))
            mesh.CreateSubdivisionSchemeAttr("none")
            m = mesh.GetPrim()
            if physical:
                UsdPhysics.CollisionAPI.Apply(m)
                UsdPhysics.MeshCollisionAPI.Apply(m).CreateApproximationAttr("convexHull")
                physx(m, "Collision", "contactOffset", 0.00025)
                physx(m, "Collision", "restOffset", 0.0)
                UsdShade.MaterialBindingAPI.Apply(m).Bind(
                    walnut if name == "frame" else paint, materialPurpose="physics"
                )
            else:
                map_wood(mesh, wood, name, part, p, f, center)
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
    for view, eye, look, f in [
        ("Detail", [-0.08, 1.18, 1.63], [0, 0.5, 0.90], 26),
        ("RightGrip", [0.70, 1.03, 1.20], [0.115, 0.5, 0.91], 30),
        ("LeftGrip", [-0.70, 1.03, 1.20], [-0.115, 0.5, 0.91], 30),
        ("Board", [0.075, 0.982, 1.415], [0, 0.5, 0.865], 34),
        ("Profile", [0.78, 0.90, 1.17], [0, 0.505, 0.92], 26),
        ("Fit", [0.145, 0.94, 1.065], [0.06, 0.55, 0.884], 36),
        ("Overview", [0.41, 1.76, 1.78], [0.0, 0.39, 1.09], 21),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + view)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(f)
        cam.CreateHorizontalApertureAttr(24.0)
        cam.CreateVerticalApertureAttr(15.0)
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {
                "position": Gf.Vec3d(-0.08, 1.18, 1.63),
                "target": Gf.Vec3d(0, 0.5, 0.90),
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
    atlas()
    build(True)
    build(False)
    scene()
