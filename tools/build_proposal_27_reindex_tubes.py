"""Build the walnut rack and stoppered glassware from shared convex solids (mm)."""

from pathlib import Path

import numpy as np
from build_precision_weighing import layer, physx
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1] / "src" / "revobench"
TASK = "proposal_27_reindex_tubes"
X = np.array([-111, -37, 37, 111])
YAW = 70
CENTER = np.array([165, 567, 822.65])
COLORS = {
    "ruby": (0.82, 0.022, 0.028),
    "amber": (1.0, 0.59, 0.009),
    "azure": (0.011, 0.20, 0.88),
}
WOOD = TASK + "_walnut.png"
SCALE = TASK + "_scale.png"


def walnut():
    """Quarter-sawn grain, dark pores and four silk-screened station numbers."""
    rng = np.random.default_rng(27)
    h, w = 768, 2048
    y = np.arange(h)[:, None]

    def noise(sy, sx):
        a = gaussian_filter(rng.normal(size=(h, w)), (sy, sx), mode="wrap")
        return a / a.std()

    phase = y * 0.24 + noise(42, 180) * 1.8 + noise(12, 55) * 0.33
    grain = 1 + 0.085 * np.sin(phase) + 0.05 * np.sin(phase * 2.1)
    grain += 0.09 * noise(1.2, 33) + 0.06 * noise(8, 150) + 0.025 * noise(0.4, 1.2)
    grain -= 0.105 * np.maximum(0, noise(0.55, 7) - 0.6)
    rgb = grain[..., None] * [155, 97, 59] + noise(11, 120)[..., None] * [6, 3, 1]
    im = Image.fromarray(np.clip(rgb, 0, 255).astype("uint8"))
    pen = ImageDraw.Draw(im)
    digits = [
        [(1, 7), (5, 3), (5, 17)],
        [(1, 6), (3, 3), (8, 3), (10, 6), (10, 8), (1, 17), (11, 17)],
        [(1, 3), (10, 3), (6, 9), (10, 11), (10, 15), (8, 17), (3, 17), (1, 15)],
        [(8, 17), (8, 3), (0, 13), (11, 13)],
    ]
    for x, points in zip(X, digits, strict=True):
        u = int((x + 160) * 6.4)
        for v, flip in ((384 - 24 * 6.4, -1), (384 + 24 * 6.4, 1)):
            pen.line(
                [(u + flip * (i - 5) * 3, v + flip * (j - 10) * 3) for i, j in points],
                (255, 228, 166),
                5,
                joint="curve",
            )
    im.save(ROOT / "textures" / WOOD)


def enamel():
    """Continuous glass with a fired-in scale and an identifying neck band."""
    im = Image.new("RGB", (1024, 1800 * 3), (218, 238, 240))
    pen = ImageDraw.Draw(im)
    ink = (30, 67, 87)
    font = ImageFont.load_default(size=43)
    for i, tint in enumerate(((234, 26, 45), (255, 202, 12), (14, 101, 242))):
        base = (i + 1) * 1800
        pen.rectangle((0, base - 1770, 1024, base - 1650), fill=tint)
        for j in range(960):
            a = min(1, max(0, (j - 640) / 320))
            rgb = (int(166 + a * 52), int(218 + a * 20), int(230 + a * 10))
            pen.line((0, base - j - 1, 1024, base - j - 1), rgb)
        for u in (256, 768):
            for j in range(5, 34):
                y = base - 92 - j * 46
                long = j % 5 == 0
                pen.line(
                    (u - 85, y, u + (23 if long else -18), y), ink, 8 if long else 5
                )
                if long:
                    pen.text((u + 40, y), str(j), ink, font=font, anchor="lm")
            pen.text((u + 38, base - 1608), "mL", ink, font=font, anchor="lm")
    im.save(ROOT / "textures" / SCALE)


def circle(radius, z, x=0, count=48):
    t = np.arange(count) * (2 * np.pi / count)
    return np.column_stack(
        (x + radius * np.cos(t), radius * np.sin(t), np.full(count, z))
    )


def turned(profile, x=0, n=48):
    return np.vstack([circle(r, z, x, n) for r, z in profile])


def board(z0, z1, r, bevel):
    """Through bores with a cut bevel. The lower board also has a solid floor."""
    for x in X:
        for i in range(32):
            pts = []
            for t in np.array([i, i + 1]) * (np.pi / 16):
                dx, dy = np.cos(t), np.sin(t)
                for radius, z in [(r, z0), (r, z1 - bevel), (r + bevel, z1)]:
                    pts.append((x + dx * radius, dy * radius, z))
                a, b = np.array([dx, dy]) / max(abs(dx), abs(dy))
                for inset, z in [
                    (1.1 if z0 > 12 else 0, z0),
                    (0, z0 + 1.1),
                    (0, z1 - 1.1),
                    (1.1, z1),
                ]:
                    # Only the edges on the outside of the board are eased.
                    edge = 37 - (inset if x * a > 74 else 0)
                    pts.append((x + a * edge, b * (37 - inset), z))
            yield np.array(pts)


def rack():
    yield (
        "foot",
        np.array(
            [
                (i * (148 - d), j * (37 - d), h)
                for h, d in [(0, 2), (2, 0), (12, 0)]
                for i in (-1, 1)
                for j in (-1, 1)
            ]
        ),
    )
    for p in board(12, 17, 6.3, 4.7):
        yield "well", p
    for p in board(63, 76, 13.75, 1.15):
        yield "deck", p
    for x in (-135, 135):
        for profile in (
            [(11.3, 17), (11.3, 21), (10.6, 22), (8.2, 24)],
            [(8.2, 26), (8.2, 54)],
            [(8.2, 56), (10.6, 58), (11.3, 59), (11.3, 63)],
        ):
            yield "post", turned(profile, x, 32)
        for z in (24, 54):
            yield "brass", turned([(8.45, z), (8.45, z + 2)], x, 32)


def tube():
    # A lathed round end, sealed barrel, rolled bead and recessed silicone stopper.
    a = np.linspace(np.arcsin(3.4 / 11), np.pi / 2, 6)
    end = [(11 * np.sin(t), 11 * (np.cos(a[0]) - np.cos(t))) for t in a]
    for i in range(len(end) - 1):
        yield "round", turned(end[i : i + 2], n=32)
    yield "glass", np.vstack([circle(11, end[-1][1], count=32), circle(11, 35)])
    for mat, bottom, top in [
        ("signal", 35, 40),
        ("glass", 40, 64),
        ("frost", 64, 110),
        ("signal", 110, 118),
        ("ivory", 118, 119.5),
    ]:
        yield mat, turned([(11, bottom), (11, top)])
    yield "lip", turned([(11, 119.5), (10.3, 121)])
    yield "lip", turned([(10.3, 121), (11, 122), (11, 123), (10.3, 124)])
    yield "stopper", turned([(9.3, 124), (9.3, 125), (9, 125.5)])
    yield "signal", turned([(10.35, 125.5), (10.35, 127), (9.55, 128)])


def hull(points):
    h = ConvexHull(points)
    f = h.simplices.copy()
    a, b, c = points[f].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * h.equations[:, :3]).sum(1) < 0
    f[flip] = f[flip, ::-1]
    return f


def mesh(stage, path, points, faces):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((points / 1000).astype("f")))
    m.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 3))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype("i")))
    m.CreateSubdivisionSchemeAttr("none")
    return m


def surface(stage, name, color, rough, metal=0, opacity=1):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    types = Sdf.ValueTypeNames
    shader.CreateInput("roughness", types.Float).Set(float(rough))
    shader.CreateInput("metallic", types.Float).Set(float(metal))
    shader.CreateInput("opacity", types.Float).Set(float(opacity))
    if opacity < 1:
        shader.CreateInput("ior", types.Float).Set(1.46)
    diffuse = shader.CreateInput("diffuseColor", types.Color3f)
    if name in ("walnut", "frost"):
        st = UsdShade.Shader.Define(stage, path + "/st")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", types.String).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/grain")
        tex.CreateIdAttr("UsdUVTexture")
        png = WOOD if name == "walnut" else SCALE
        tex.CreateInput("file", types.Asset).Set(Sdf.AssetPath("../textures/" + png))
        tex.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
        tex.CreateInput("st", types.Float2).ConnectToSource(
            st.CreateOutput("result", types.Float2)
        )
        diffuse.ConnectToSource(tex.CreateOutput("rgb", types.Float3))
    else:
        diffuse.Set(Gf.Vec3f(*color))
    mat.CreateSurfaceOutput().ConnectToSource(
        shader.CreateOutput("surface", types.Token)
    )
    return mat


def display(stage, path, groups, materials):
    pieces = {}
    is_tube = path.split("/")[-1] in COLORS
    for key, p in groups:
        f = hull(p)
        if is_tube:
            # Internal contact-piece end faces are not part of the outer skin.
            # Leaving them in the optical mesh also darkens transparent glass.
            z = p[f, 2]
            f = f[(np.ptp(z, axis=1) != 0) | (z[:, 0] == 0) | (z[:, 0] == 128)]
        mat = materials["frost" if is_tube and p[:, 2].max() <= 119.5 else key]
        pieces.setdefault(mat, []).append((key, p, f))
    if is_tube:
        # Exposed annuli at the rolled lip and the underside of the stopper.
        for key, z, r0, r1 in [("lip", 124, 10.3, 9.3), ("signal", 125.5, 9, 10.35)]:
            p = turned([(r0, z), (r1, z)])
            i = np.arange(48)
            j = (i + 1) % 48
            f = np.vstack([np.c_[i, j, i + 48], np.c_[j, j + 48, i + 48]])
            pieces[materials[key]].append((key, p, f))
    for mat, parts in pieces.items():
        coords, indices, uv = [], [], []
        offset = 0
        for key, p, f in parts:
            coords.append(p)
            indices.append(f + offset)
            offset += len(p)
            if mat.GetPrim().GetName() == "walnut":
                a, b, c = p[f].transpose(1, 0, 2)
                normal = np.cross(b - a, c - a)
                horizontal = (np.argmax(abs(normal), axis=1) == 2)[:, None]
                x, y, z = p[f].transpose(2, 0, 1)
                if key == "post":
                    u, v = z / 160, 0.07 + (x - np.sign(x) * 135 + y) / 360
                else:
                    u = (x + 160) / 320
                    v = np.where(
                        horizontal, y / 120 + 0.5, 0.05 + (z - p[:, 2].min()) / 105
                    )
                    if key != "deck":
                        v = 0.04 + v * 0.21
                uv.append(np.stack([u, v], -1).reshape(-1, 2))
            if mat.GetPrim().GetName() == "frost":
                x, y, z = p[f].transpose(2, 0, 1)
                u = np.unwrap(np.arctan2(y, x), axis=1) / (2 * np.pi) + 0.5
                slot = list(COLORS).index(path.split("/")[-1])
                uv.append(np.stack([u, (z / 120 + 2 - slot) / 3], -1).reshape(-1, 2))
        obj = mesh(
            stage,
            path + "/" + mat.GetPrim().GetName(),
            np.vstack(coords),
            np.vstack(indices),
        )
        UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mat)
        if is_tube:
            obj.CreateDoubleSidedAttr(True)
        if mat.GetPrim().GetName() == "frost":
            n = np.vstack(coords).copy()
            n[:, 2] = np.minimum(n[:, 2] - np.sqrt(11**2 - 3.4**2), 0)
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            obj.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n.astype("f")))
            obj.SetNormalsInterpolation("vertex")
        if uv:
            st = UsdGeom.PrimvarsAPI(obj).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
            )
            st.Set(Vt.Vec2fArray.FromNumpy(np.vstack(uv).astype("f")))


def build(physical):
    stage = layer()
    prefix = "" if physical else "/World"
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(
            str(ROOT / "models/stack_blocks_physics.usdc"), "/Table"
        )
        physx(table, "ContactReport", "threshold", 0.0)
        for p in table.GetChildren():
            if p.HasAPI(UsdPhysics.CollisionAPI):
                physx(p, "Collision", "contactOffset", 0.00025)
                physx(p, "Collision", "restOffset", 0.0)
        friction = []
        for name, static, dynamic in [("Slide", 0.28, 0.23), ("Grip", 0.95, 0.85)]:
            mat = UsdShade.Material.Define(stage, "/" + name)
            api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            api.CreateStaticFrictionAttr(static)
            api.CreateDynamicFrictionAttr(dynamic)
            api.CreateRestitutionAttr(0.0)
            friction.append(mat)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        wood = surface(stage, "walnut", None, 0.42)
        materials = dict.fromkeys(("foot", "well", "deck", "post"), wood)
        materials.update(
            brass=surface(stage, "brass", (0.76, 0.43, 0.15), 0.25, 0.78),
            frost=surface(stage, "frost", None, 0.27, 0.04, 0.95),
            lip=surface(stage, "lip", (0.56, 0.79, 0.86), 0.14, 0.22, 0.95),
            stopper=surface(stage, "seal", (0.09, 0.11, 0.13), 0.65, 0.98),
        )
    UsdGeom.Xform.Define(stage, prefix + "/Objects")
    angle = np.radians(YAW)
    for i, name in enumerate(("rack", *COLORS)):
        path = prefix + "/Objects/" + name
        body = UsdGeom.Xform.Define(stage, path)
        pos = CENTER.copy()
        if i:
            pos += (X[i - 1] * np.cos(angle), X[i - 1] * np.sin(angle), 12.1)
        body.AddTranslateOp().Set(Gf.Vec3d(*(pos / 1000)))
        body.AddOrientOp().Set(
            Gf.Quatf(float(np.cos(angle / 2)), 0, 0, float(np.sin(angle / 2)))
        )
        parts = rack() if i == 0 else tube()
        if physical:
            prim = body.GetPrim()
            api = UsdPhysics.RigidBodyAPI.Apply(prim)
            api.CreateRigidBodyEnabledAttr(True)
            api.CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.54 if i == 0 else 0.029)
            physx(prim, "RigidBody", "sleepThreshold", 0.0)
            physx(prim, "ContactReport", "threshold", 0.0)
            for j, (key, p) in enumerate(parts):
                part = mesh(stage, f"{path}/{key}_{j}", p, hull(p)).GetPrim()
                UsdPhysics.CollisionAPI.Apply(part)
                UsdPhysics.MeshCollisionAPI.Apply(part).CreateApproximationAttr(
                    "convexHull"
                )
                physx(part, "Collision", "contactOffset", 0.00025)
                physx(part, "Collision", "restOffset", 0.0)
                grip = i != 0 and p[:, 2].min() >= 64
                UsdShade.MaterialBindingAPI.Apply(part).Bind(
                    friction[int(grip)], materialPurpose="physics"
                )
        else:
            if i:
                materials["signal"] = surface(stage, name, COLORS[name], 0.37, 0, 0.98)
            display(stage, path, parts, materials)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    if physical:
        out.GetPrimAtPath("/Table").referenceList.explicitItems = [
            Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
        ]
    out.Export(
        str(ROOT / "models" / (TASK + ("_physics" if physical else "") + ".usdc"))
    )


def scene():
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    eye = [-0.58, 1.06, 1.34]
    look = [0.165, 0.56, 0.98]
    for view, pos, aim, f in [
        ("Detail", eye, look, 37),
        ("Profile", [-0.57, 0.755, 1.125], [0.16, 0.57, 0.99], 34),
        ("Grip", [-0.265, 0.64, 1.105], [0.137, 0.49, 0.955], 37),
        ("Overview", [-0.70, 1.77, 1.70], [0.05, 0.42, 1.11], 22),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + view)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(f)
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        cam.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*pos), Gf.Vec3d(*aim), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    out.customLayerData = {
        "cameraSettings": {
            "Perspective": {"position": Gf.Vec3d(*eye), "target": Gf.Vec3d(*look)},
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
    out.GetPrimAtPath("/World").referenceList.explicitItems = [
        Sdf.Reference("../models/studio.usdc"),
        Sdf.Reference(f"../models/{TASK}.usdc"),
    ]
    (ROOT / "scenes" / (TASK + ".usda")).write_text(
        out.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    walnut()
    enamel()
    build(True)
    build(False)
    scene()
