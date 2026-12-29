"""Author the bakery counter and two-piece spring tongs in millimetres with usd-core 24.5."""

from itertools import pairwise
from math import cos, pi, sin
from random import Random

import numpy as np
from build_bun_weighing import bar, block, hull, joint, object_pair, pin, slab, surface
from build_common import MODELS, box, layer, xform
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

STEEL = (0.49, 0.55, 0.56)
EDGE = (0.022, 0.161, 0.17)
COPPER = (0.68, 0.28, 0.072)
WALNUT = (0.235, 0.069, 0.022)
WOOD = (0.58, 0.275, 0.10)
RUBBER = (0.032, 0.061, 0.065)
GOLD = (0.88, 0.355, 0.065)
RACK = (285, 510, 1104.5)
BOARD = (96, 525, 844)
TRAY = (-109, 525, 841)
PROFILE = [(23, 0), (28, 5), (32, 14), (32, 23), (28, 33), (19, 40), (6, 44)]


def matte(root, name, color, roughness, texture=None):
    stage = root.GetStage()
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    diffuse.Set(color)
    if texture:
        reader = UsdShade.Shader.Define(stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Albedo")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath("../textures/" + texture)
        )
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        diffuse.ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def score(x, y, seeded):
    # A split baton and a sesame roll with individual baker's slashes.
    if not seeded:
        offset = x - 3.2 * np.sin(0.085 * y) - 0.12 * y
        return np.exp(-((y / 40) ** 6) - (offset / 5.2) ** 2)
    return np.maximum.reduce(
        [
            np.exp(-((x / 20) ** 4) - ((y - slope * x - c) / width) ** 2)
            for c, slope, width in ((-24, 0.44, 3.9), (1, 0.61, 4.4), (26, 0.52, 3.6))
        ]
    )


def bake(mesh, points, seeded):
    """Lay the flanks out beyond the crown, without a seam at the ends of a roll."""
    x, y, z = points.reshape(-1, 3).T
    xy = np.column_stack((x, y / 1.74))
    uv = xy * (np.where(z < 23, (55 - z) / np.linalg.norm(xy, axis=1), 1) / 112)[:, None]
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    st.Set(Vt.Vec2fArray.FromNumpy((uv + 0.5).astype("f")))

    rng = np.random.default_rng(274 + seeded)
    axis = np.linspace(-56, 56, 768)
    x, y = np.meshgrid(axis, -axis)
    radius = np.hypot(x, y)
    y *= 1.74
    grain = rng.standard_normal(x.shape)
    fleck = np.sin(0.34 * x + 0.23 * y) * np.sin(0.38 * y)
    cut = score(x + 0.52 * grain, y + fleck, seeded)
    lip = 4 * cut * (1 - cut)
    # Blistered, dark edges, with the pale inside visible through each slash.
    toast = (
        0.95 + 0.08 * fleck + 0.09 * grain + 0.07 * np.sin(1.7 * x + np.sin(y)) * np.cos(1.2 * y)
    )
    toast *= 1 - 0.33 * lip - 0.24 * np.exp(-(((radius - 29) / 6) ** 2))
    toast += 0.22 * np.exp(-(((radius - 41) / 5) ** 2))
    shade = np.array([189, 95, 34] if seeded else [217, 130, 49])
    crumb = np.array([254, 221, 159])
    blend = np.clip(1.65 * cut**1.4, 0, 1)[..., None]
    rgb = (shade * (1 - blend) + crumb * blend) * toast[..., None]
    rgb[radius > 55.5] = shade
    filename = "bakery_sesame.png" if seeded else "bakery_split.png"
    Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")).save(
        MODELS.parent / "textures" / filename
    )
    return filename


def crust(root, seeded):
    """Sample the same profile as the collision hull, scoring only the crown."""
    rng = Random(501 + seeded)
    loops = []
    rings = PROFILE + [(0.05, 44.4)]
    for (ra, za), (rb, zb) in pairwise(rings):
        steps = 2 * max(abs(za - zb), abs(ra - rb))
        for k in range(int(steps)):
            t = k / steps
            r, z = ra + (rb - ra) * t, za + (zb - za) * t
            ring = []
            for j in range(176):
                a = j * 2 * pi / 176
                x, y = r * cos(a), 1.74 * r * sin(a)
                grain = rng.uniform(-1, 1)
                fleck = sin(0.34 * x + 0.23 * y + sin(0.53 * z)) * sin(0.38 * y - 0.1 * z)
                crown = min(1, max(0, (z - 27) / 7))
                depth = crown * score(x + grain * 0.47, y + fleck, seeded)
                lip = 4 * depth * (1 - depth)
                height = z + crown * (0.13 * grain + 0.19 * fleck) - 3 * depth + 1.4 * lip
                ring.append((x, y, height))
            loops.append(ring)
    mesh = surface(root, "crust", loops, GOLD)
    points = np.array(loops)
    around = np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)
    normals = np.cross(around, np.gradient(points, axis=0))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3).astype("f")))
    mesh.SetNormalsInterpolation("vertex")
    texture = bake(mesh, points, seeded)
    name = "SesameCrust" if seeded else "SplitCrust"
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(matte(root, name, GOLD, 0.86, texture))
    if seeded:
        sesame = matte(root, "Sesame", (0.85, 0.61, 0.32), 0.77)
        # Place sesame on the uncut slopes, following the local normal.
        for i in range(85):
            a = rng.uniform(0, 2 * pi)
            r = rng.uniform(7, 26)
            x, y = r * cos(a), 1.74 * r * sin(a)
            if score(x, y, seeded) > 0.1:
                continue
            slope = 4 / 13 if r < 19 else 7 / 9
            z = 40 + (19 - r) * slope
            seed = UsdGeom.Sphere.Define(root.GetStage(), root.GetPath().AppendChild(f"sesame_{i}"))
            seed.CreateRadiusAttr(0.001)
            seed.AddTranslateOp().Set(Gf.Vec3d(x, y, z + 0.27) / 1000)
            up = Gf.Vec3d(0, 0, 1)
            normal = Gf.Vec3d(slope * cos(a), slope * sin(a) / 1.74, 1)
            seed.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(up, normal).GetQuat()))
            seed.AddRotateZOp().Set(rng.uniform(0, 180))
            seed.AddScaleOp().Set(Gf.Vec3f(0.78, 1.65, 0.5))
            seed.CreateDisplayColorAttr([(0.96, 0.716, 0.39)])
            UsdShade.MaterialBindingAPI.Apply(seed.GetPrim()).Bind(sesame)


def tool(view, sim):
    UsdGeom.Xform.Define(sim, "/Tongs")
    arms = []
    for s, side in ((1, "palm"), (-1, "fingers")):
        arm = object_pair(view, sim, side + "_arm", "/Tongs/" + side, RACK, 0.057)
        for part in arm:
            orient_on_counter(part)
        arms.append(arm)
        bar(arm, "shoulder", (s * 3, 0), (s * 16, -23), 4, 18, STEEL)
        bar(arm, "spine", (s * 16, -21), (s * 16, -121), 4, 19, STEEL)
        for p, color in zip(arm, (WALNUT, None)):
            shape = xform(p.GetStage(), str(p.GetPath()) + "/grip", (s * 16, 0, 0))
            body = hull(shape, "inlay", [(5, -121), (7, -117), (7, -23), (5, -20)], color, 20)
            UsdGeom.Xformable(body).AddScaleOp().Set(Gf.Vec3f(1, 1.95, 1))
        bar(arm, "shaft", (s * 16, -118), (s * 47, -219), 4, 18, STEEL)
        bar(arm, "blade", (s * 47, -217), (s * 48, -257), 4.2, 38, STEEL)
        block(arm, "face", (s * 44, 0, -245), (9, 41, 27), RUBBER, -s * 3.5)
        block(arm, "toe", (s * 42, 0, -258), (10, 41, 3), RUBBER)
        for k in (33, 109):
            pin(arm[0], f"rivet_{k}", (s * 16, 0, -k), 1.9, 27.8, COPPER)
        for i in range(5):
            pin(arm[0], f"rib_{i}", (s * (40 - 0.31 * i), 0, -234 - 5 * i), 0.98, 41.2, RUBBER)
    head = arms[0][0]
    pin(head, "pivot", (0, 0, 0), 6.5, 22, STEEL)
    pin(head, "washer", (0, 0, 0), 4.9, 23, RUBBER)
    pin(head, "rivet", (0, 0, 0), 3.8, 24, COPPER)
    for i in range(5):
        pin(head, f"coil_{i}", (0, i * 3.6 - 7.2, 0), 7.2, 2.7, EDGE)
    owner = arms[0][1]
    UsdPhysics.ArticulationRootAPI.Apply(owner)
    joint(
        UsdPhysics.RevoluteJoint.Define(sim, "/Tongs/hinge"),
        owner,
        arms[1][1],
        (0, 0, 0),
        "Y",
        (-12.5, 0.0),
        1.75 * pi / 180,
        0.036 * pi / 180,
        12.0,
    )


def orient_on_counter(part):
    # Across the short axis of each roll. This puts the near grip under the thumb.
    attr = part.GetAttribute("xformOp:orient")
    if not attr:
        attr = UsdGeom.Xformable(part).AddOrientOp().GetAttr()
    attr.Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d.ZAxis(), -90).GetQuat()))


def counter(view, sim):
    frame = (xform(view, "/World/Counter", (0, 0, 0)), xform(sim, "/Counter", (0, 0, 0)))
    x, y, _ = RACK
    decor, static = frame
    box(static, "stand", (x, y, 833.75), (99, 132, 22.5), None)
    slab(decor, "stand", (x, y, 833.75), (99, 132, 22.5), 14, WALNUT, 3)
    slab(decor, "mat", (x, y, 844.68), (69, 120, 1), 9, EDGE, 0.35)
    for s, side in ((1, "a"), (-1, "b")):
        block(frame, "stop_" + side, (x, y + s * 55, 851), (50, 6, 12), WALNUT)
        block(frame, "end_" + side, (x + s * 26, y, 851), (6, 108, 12), WALNUT)
    for name, (x, y, z) in (("board", BOARD), ("tray", TRAY)):
        box(static, name, (x, y, (822.5 + z) / 2), (172, 302, z - 822.5), None)
    x, y, z = BOARD
    slab(decor, "board", (x, y, 833), (172, 302, 21), 15, WOOD, 3)
    for i in range(9):
        light = (1, 0.85, 0.96, 0.92, 1.08)[i % 5]
        slab(
            decor,
            f"stave_{i}",
            (x + 17 * (i - 4), y, z - 0.4),
            (16.96, 282, 0.8),
            3,
            tuple(c * light for c in WOOD),
            0.17,
        )
    x, y, z = TRAY
    slab(decor, "tray", (x, y, 831.5), (172, 302, 18), 16, EDGE, 3)
    slab(decor, "paper", (x, y, z - 0.37), (148, 278, 0.74), 8, (0.94, 0.825, 0.63), 0.32)
    for s, side in ((1, "a"), (-1, "b")):
        for name, center, size in (
            ("side", (x + s * 81, y, z + 2), (8, 278, 6)),
            ("end", (x, y + s * 146, z + 2), (148, 8, 6)),
        ):
            box(static, name + side, center, size, None)
            slab(decor, name + side, center, size, 4, EDGE, 2)
    for i, yy in enumerate((458, 592)):
        pair = object_pair(
            view,
            sim,
            "loaf_" + str(i + 1),
            "/loaf_" + str(i + 1),
            (BOARD[0], yy, BOARD[2] + 0.15),
            0.038,
        )
        for part in pair:
            orient_on_counter(part)
        crust(pair[0], seeded=i == 1)
        shape = hull(pair[1], "roll", PROFILE, None, 32)
        UsdGeom.Xformable(shape).AddScaleOp().Set(Gf.Vec3f(1, 1.74, 1))


def main():
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    mat = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    mat.CreateStaticFrictionAttr(1.0)
    mat.CreateDynamicFrictionAttr(0.9)
    mat.CreateRestitutionAttr(0.0)
    tool(view, sim)
    counter(view, sim)
    view.GetRootLayer().Export(str(MODELS / "bakery_tongs.usdc"))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [Sdf.Reference("./stack_blocks_physics.usdc", "/Table")]
    out.Export(str(MODELS / "bakery_tongs_physics.usdc"))


if __name__ == "__main__":
    main()
