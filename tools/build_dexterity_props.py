"""Build the display surfaces for typing, juggling, coin rolling and pen spinning.

Dimensions are millimetres. The workstation uses its passive switch model as
the layout master. All four props use closed surfaces for RevoSim MT.
"""

import numpy as np
from build_common import MODELS, layer, xform
from PIL import Image, ImageDraw, ImageFont
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.ndimage import gaussian_filter

TEXTURES = MODELS.parent / "textures"
T = Sdf.ValueTypeNames


def finish(root, name, color, metal=0.0, rough=0.5, texture=None, normal=None):
    stage = root.GetStage()
    path = f"{root.GetPath()}/Looks/{name}"
    paint = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", T.Float).Set(metal)
    shader.CreateInput("roughness", T.Float).Set(rough)
    shader.CreateInput("diffuseColor", T.Color3f).Set(color)
    paint.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", T.Token))
    if texture or normal:
        reader = UsdShade.Shader.Define(stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", T.String).Set("st")
        for key, file, kind in (
            ("diffuseColor", texture, T.Color3f),
            ("normal", normal, T.Normal3f),
        ):
            if not file:
                continue
            tex = UsdShade.Shader.Define(stage, path + "/" + key)
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", T.Asset).Set(
                Sdf.AssetPath(f"../textures/{file}.png")
            )
            tex.CreateInput("st", T.Float2).ConnectToSource(
                reader.CreateOutput("result", T.Float2)
            )
            tex.CreateInput("sourceColorSpace", T.Token).Set(
                "raw" if key == "normal" else "sRGB"
            )
            if key == "normal":
                tex.CreateInput("scale", T.Float4).Set((2, 2, 2, 1))
                tex.CreateInput("bias", T.Float4).Set((-1, -1, -1, 0))
            shader.CreateInput(key, kind).ConnectToSource(
                tex.CreateOutput("rgb", T.Float3)
            )
    return paint


def mesh(parent, name, points, triangles, paint, uv=None):
    p = UsdGeom.Mesh.Define(parent.GetStage(), parent.GetPath().AppendChild(name))
    xyz = np.asarray(points).reshape(-1, 3) * 0.001
    faces = np.asarray(triangles, dtype="i").reshape(-1, 3)
    p.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz.astype("f")))
    p.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 3))
    p.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    p.CreateExtentAttr([tuple(xyz.min(0)), tuple(xyz.max(0))])
    p.CreateSubdivisionSchemeAttr("none")
    # Smooth the turned parts without rounding a second time at render time.
    a, b, c = xyz[faces].transpose(1, 0, 2)
    normals = np.zeros_like(xyz)
    cross = np.cross(b - a, c - a)
    cross /= np.maximum(1e-20, np.linalg.norm(cross, axis=1, keepdims=True))
    for i in faces.T:
        np.add.at(normals, i, cross)
    normals /= np.maximum(1e-20, np.linalg.norm(normals, axis=1, keepdims=True))
    p.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype("f")))
    p.SetNormalsInterpolation("vertex")
    if uv is not None:
        st = np.asarray(uv, dtype="f").reshape(-1, 2)
        mode = "vertex" if len(st) == len(xyz) else "faceVarying"
        UsdGeom.PrimvarsAPI(p).CreatePrimvar("st", T.TexCoord2fArray, mode).Set(
            Vt.Vec2fArray.FromNumpy(st)
        )
    UsdShade.MaterialBindingAPI.Apply(p.GetPrim()).Bind(paint)
    return p


def skin(rows, sides):
    """Triangles joining successive counterclockwise sections."""
    i = np.arange((rows - 1) * sides)
    j = i + 1 - sides * ((i + 1) % sides == 0)
    return np.column_stack((i, j, j + sides, i, j + sides, i + sides)).reshape(-1, 3)


def closed(rings, lo=None, hi=None):
    rings = np.asarray(rings)
    rows, sides, _ = rings.shape
    points = np.vstack(
        (
            rings.reshape(-1, 3),
            rings[0].mean(0) if lo is None else lo,
            rings[-1].mean(0) if hi is None else hi,
        )
    )
    i = np.arange(sides)
    j = (i + 1) % sides
    end = (rows - 1) * sides
    faces = np.vstack(
        (
            np.column_stack((j, i, i * 0 + rows * sides)),
            skin(rows, sides),
            np.column_stack((end + i, end + j, i * 0 + rows * sides + 1)),
        )
    )
    return points, faces


def rounded(width, depth, radius, z, n=5):
    # The extra mid-edge vertices carry the key dish across the long edges.
    angles = np.arange(4)[:, None] * np.pi / 2 + np.linspace(0, np.pi / 2, n)
    centers = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * (
        np.array([width, depth]) / 2 - radius
    )
    corners = centers[:, None] + radius * np.stack(
        (np.cos(angles), np.sin(angles)), axis=2
    )
    mid = (corners[:, -1] + np.roll(corners[:, 0], -1, axis=0)) * 0.5
    xy = np.concatenate((corners, mid[:, None]), axis=1).reshape(-1, 2)
    return np.column_stack((xy, np.full(len(xy), z)))


def slab(root, name, center, size, radius, bevel, paint):
    w, d, h = size
    rings = [
        rounded(w - 2 * b, d - 2 * b, radius - b, z - h / 2) + center
        for z, b in ((0, bevel), (bevel, 0), (h - bevel, 0), (h, bevel))
    ]
    return mesh(root, name, *closed(rings), paint)


LEGENDS = (
    ["Esc", *"1234567890-=", "Backspace"]
    + ["Tab", *"QWERTYUIOP[]\\"]
    + ["Caps Lock", *"ASDFGHJKL;'", "Enter"]
    + ["Shift", *"ZXCVBNM,./", "Shift"]
    + ["Ctrl", "Win", "Alt", "", "Alt", "Fn", "Menu", "Ctrl"]
)
SYMBOLS = dict(zip("1234567890-=[]\\;',./", '!@#$%^&*()_+{}|:"<>?'))


def keyboard():
    path = MODELS / "type_text_physics.usdc"
    physics = Usd.Stage.Open(str(path))
    view = layer()
    root = UsdGeom.Xform.Define(view, "/Keyboard").GetPrim()
    view.SetDefaultPrim(root)
    base = xform(view, "/Keyboard/base", (0, 0, 0))
    shell = finish(root, "Anodized", (0.032, 0.097, 0.106), 0.76, 0.31)
    trim = finish(root, "Chamfer", (0.24, 0.39, 0.40), 0.83, 0.24)
    foot = finish(root, "Rubber", (0.013, 0.020, 0.022), rough=0.83)
    plate = finish(root, "Plate", (0.039, 0.051, 0.067), 0.45, 0.46)
    pbt = finish(root, "PBT", (0.65, 0.66, 0.63), rough=0.53, texture="type_text_pbt")
    slab(base, "case", (0, 0, 9.5), (393, 144, 16.5), 8, 1.75, shell)
    slab(base, "lip", (0, 0, 17.35), (390.0, 141, 0.94), 6.7, 0.34, trim)
    slab(base, "deck", (0, 0, 17.62), (387.5, 138.5, 0.60), 5.6, 0.18, shell)
    slab(base, "plate", (0, 0, 17.9), (378, 128, 0.2), 4, 0.08, plate)
    for j in (-1, 1):
        slab(
            base, f"foot_{int(j > 0)}", (0, 57 * j, 0.7), (361, 14, 1.4), 5, 0.33, foot
        )
    for name in ("monitor", "stand", "glass"):
        src = physics.GetPrimAtPath("/Keyboard/base/" + name)
        if name == "glass":
            loc, size = (0, 341, 350), (700, 2, 290)
            paint = finish(root, "Glass", (0.022, 0.044, 0.057), 0.05, 0.31)
        else:
            loc, size = [
                np.array(src.GetAttribute("xformOp:" + op).Get()) * 1000
                for op in ("translate", "scale")
            ]
            paint = plate if name == "monitor" else shell
        slab(
            base,
            name,
            loc,
            size,
            min(4, size[1] * 0.4),
            min(1.2, size[1] * 0.25),
            paint,
        )
    screen = UsdGeom.Mesh.Define(view, "/Keyboard/base/text")
    screen.CreateDoubleSidedAttr(True)
    screen.CreateDisplayColorAttr([(0.56, 1.0, 0.71)])
    screen.CreateSubdivisionSchemeAttr("none")
    pixels = 256
    atlas = Image.new("RGB", (8 * pixels, 8 * pixels))
    for i, label in enumerate(LEGENDS):
        key = physics.GetPrimAtPath(f"/Keyboard/key_{i:02d}")
        width = 1000 * key.GetChild("cap").GetAttribute("xformOp:scale").Get()[0]
        # Hollow PBT with a switch stem. Each extra mm adds about 30 mm²
        # of crown, front and rear wall section at 1.35 g/cm³.
        mass = 0.003 + (width - 22.2) * 0.000041
        UsdPhysics.MassAPI(key).GetMassAttr().Set(mass)
        loc = np.array(key.GetAttribute("xformOp:translate").Get()) * 1000
        part = xform(view, key.GetPath(), tuple(loc))
        for j, offset in enumerate([0, -52, 52] if i == 56 else [0]):
            slab(
                base,
                f"guide_{i}_{j}",
                (loc[0] + offset, loc[1], 20.3),
                (15, 15, 4.6),
                1.6,
                0.48,
                foot,
            )
            slab(part, f"stem_{j}", (offset, 0, -11.25), (9, 9, 4.5), 1, 0.3, plate)
        # Sloped shoulders, rounded upper edge and a shallow cylindrical dish.
        outline = [
            (0.38, -9),
            (0, -8.62),
            (0.06, -7.4),
            (1.44, -1.15),
            (1.62, -0.65),
            (1.93, -0.29),
            (2.37, -0.09),
            (2.8, 0),
        ]
        rings = [
            rounded(width - 2 * b, 22 - 2 * b, 2.35 - 0.24 * b, z) for b, z in outline
        ]
        for scale in (0.87, 0.66, 0.43, 0.2):
            rings.append(rings[7] * [scale, scale, 1])
        for ring in rings[4:]:
            y = ring[:, 1] / 8.2
            ring[:, 2] -= 0.21 * (1 - np.minimum(1, y**2))
        pts, faces = closed(rings, hi=[0, 0, -0.21])
        # Dye-sublimated legends share one antialiased atlas. Wide keys
        # use the same print scale as one-unit caps.
        bg, ink = (231, 230, 218), (26, 51, 58)
        if i in (0, 40):
            bg, ink = (16, 144, 145), (249, 247, 226)
        elif i in (13, 14, 28, 41, 52, 53, 54, 55, 57, 58, 59, 60):
            bg, ink = (55, 77, 88), (240, 244, 232)
        elif i == 56:
            bg = (166, 194, 188)
        tile = Image.new("RGB", (round(width * 18), 396), bg)
        draw = ImageDraw.Draw(tile)
        if label in SYMBOLS:
            draw.text(
                (tile.width / 2 - 44, 242),
                label,
                ink,
                ImageFont.load_default(100),
                anchor="mm",
                stroke_width=4,
            )
            draw.text(
                (tile.width / 2 + 51, 141),
                SYMBOLS[label],
                ink,
                ImageFont.load_default(72),
                anchor="mm",
                stroke_width=3,
            )
        elif label:
            draw.text(
                (tile.width / 2, 198),
                label,
                ink,
                ImageFont.load_default(118 if len(label) == 1 else 78),
                anchor="mm",
                stroke_width=4 if len(label) == 1 else 0,
            )
        if label in ("F", "J"):
            draw.rounded_rectangle((160, 304, 240, 315), 5, fill=ink)
        x, y = i % 8, i // 8
        atlas.paste(
            tile.resize((pixels, pixels), Image.Resampling.LANCZOS),
            (x * pixels, y * pixels),
        )
        uv = ((pts[:, :2] / [width, 22]) * 0.98 + [x + 0.5, 7.5 - y]) / 8
        mesh(part, "cap", pts, faces, pbt, uv)
    atlas.save(TEXTURES / "type_text_pbt.png")
    view.GetRootLayer().Export(str(MODELS / "typing_workstation.usdc"))
    physics.GetRootLayer().Save()


def surface_maps(name, color, height, scale):
    """Bake albedo and a tangent-space normal from the same surface pattern."""
    dy, dx = np.gradient(height)
    normal = np.stack((-dx * scale, dy * scale, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    for suffix, values in (("", color), ("_normal", (1 + normal) * 127.5)):
        Image.fromarray(np.clip(values, 0, 255).astype("uint8")).save(
            TEXTURES / f"{name}{suffix}.png"
        )


def cloth():
    # Six panels. A double row of saddle stitches follows each folded welt.
    y, x = np.indices((1024, 2048), dtype="f")
    lat = np.pi * (y + 0.5) / 1024
    u = 6 * (x + 0.5) / 2048
    distance = np.abs(u - np.rint(u)) * 37.7 * np.sin(lat)
    panel = np.array(
        [
            [229, 104, 40],
            [196, 65, 31],
            [234, 119, 46],
            [221, 84, 32],
            [195, 61, 29],
            [236, 120, 47],
        ],
        dtype="f",
    )
    base = panel[u.astype(int)]
    rng = np.random.default_rng(518)
    a, b = (
        np.pi * 2 * (x * 164 / 2048 + y * 0.021),
        np.pi * 2 * (y * 92 / 1024 - x / 64),
    )
    over = np.sin(a * 0.5) * np.sin(b * 0.5)
    weave = (1 + over) * np.cos(a) + (1 - over) * np.cos(b)
    fibre = rng.normal(0, 1, x.shape).astype("f")
    seam = np.exp(-((distance / 0.48) ** 2))
    hilo = np.exp(-(((distance - 1.34) / 0.23) ** 2)) * (0.5 + 0.5 * np.cos(lat * 94))
    stitch = np.clip(hilo * 6 - 0.7, 0, 1) * (np.sin(lat) > 0.14)
    pattern = (
        1
        + 0.185 * weave
        + 0.069 * fibre
        + 0.12 * gaussian_filter(fibre, 2)
        - 0.58 * seam
        - 0.14 * hilo
    )
    color = (base * pattern[:, :, None]) * (1 - stitch[..., None]) + stitch[
        ..., None
    ] * [254, 205, 132]
    surface_maps(
        "beanbag_twill", color, 0.23 * weave + 0.045 * fibre + 0.6 * hilo - seam, 1.45
    )


def beanbag():
    cloth()
    view = layer()
    root = UsdGeom.Xform.Define(view, "/Bag").GetPrim()
    view.SetDefaultPrim(root)
    canvas = finish(
        root,
        "Canvas",
        (0.73, 0.14, 0.04),
        rough=0.96,
        texture="beanbag_twill",
        normal="beanbag_twill_normal",
    )
    n, m = 288, 128
    phi, theta = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.arange(1, m) * np.pi / m)
    # The padded seam, puckering and minor folds all recede from the 36 mm envelope.
    d = (np.mod(phi + np.pi / 6, np.pi / 3) - np.pi / 6) * (36 * np.sin(theta))
    seam = np.exp(-((d / 0.58) ** 2))
    ripple = 0.5 + 0.5 * np.sin(25 * theta + d + 2 * np.cos(7 * phi + theta * 6))
    wrinkles = (
        (0.24 + 0.26 * np.cos(13 * theta - 3 * phi)) * ripple * np.exp(-abs(d) / 4.8)
    )
    r = 36 - 0.7 * seam - 1.4 * wrinkles - 0.17 * (1 + np.cos(8 * phi + 5 * theta))
    rings = np.stack(
        (np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta), -np.cos(theta)),
        axis=2,
    )
    pts, faces = closed(rings * r[..., None], lo=(0, 0, -35.1), hi=(0, 0, 35.1))
    uv = np.vstack(
        (
            np.column_stack((phi.ravel() / (2 * np.pi), theta.ravel() / np.pi)),
            [0, 0],
            [0, 1],
        )
    )[faces]
    u = uv[:, :, 0]
    u[(np.ptp(u, axis=1) > 0.5)[:, None] & (u < 0.5)] += 1
    u[:n, 2] = u[:n, :2].mean(1)
    u[-n:, 2] = u[-n:, :2].mean(1)
    mesh(root, "Panels", pts, faces, canvas, uv)
    view.GetRootLayer().Export(str(MODELS / "beanbag_toss.usdc"))


def die(reverse):
    """Original two-sided token die with a beaded border and concentric machining."""
    size = 1024
    axis = np.arange(size, dtype="f") - size / 2 + 0.5
    x, y = np.meshgrid(axis, -axis)
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x)
    stamp = Image.new("L", (size, size))
    draw = ImageDraw.Draw(stamp)
    for r, w in ((452, 5), (418, 3), (335, 5), (327, 2)):
        draw.ellipse((512 - r, 512 - r, 512 + r, 512 + r), outline=210, width=w)
    for t in np.arange(100) * np.pi / 50:
        u, v = 512 + 434 * np.cos(t), 512 + 434 * np.sin(t)
        draw.ellipse((u - 6, v - 6, u + 6, v + 6), fill=236)
    for word, direction, step in [("REVO BENCH", 1, 0.17), ("DEXTERITY", -1, 0.17)]:
        for i, char in enumerate(word):
            t = (i - (len(word) - 1) / 2) * step
            glyph = Image.new("L", (90, 90))
            ImageDraw.Draw(glyph).text(
                (45, 45),
                char,
                240,
                ImageFont.load_default(64),
                anchor="mm",
                stroke_width=2,
            )
            glyph = glyph.rotate(
                -direction * np.degrees(t), resample=Image.Resampling.BICUBIC
            )
            stamp.paste(
                glyph,
                (
                    round(467 + 377 * np.sin(t)),
                    round(467 - direction * 377 * np.cos(t)),
                ),
            )
    for sign in (-1, 1):
        u = 512 + sign * 376
        draw.polygon([(u - 23, 512), (u, 499), (u + 23, 512), (u, 525)], fill=212)
    if reverse:
        # A rising sun above a chain of peaks and three engraved waves.
        for t in np.linspace(-1.26, 1.26, 29):
            draw.line(
                [(512 + r * np.sin(t), 486 - r * np.cos(t)) for r in (110, 266)],
                fill=150,
                width=6,
            )
        draw.ellipse((419, 393, 605, 579), fill=235)
        draw.polygon(
            [
                (226, 595),
                (368, 451),
                (417, 500),
                (522, 389),
                (624, 508),
                (697, 442),
                (799, 595),
            ],
            fill=0,
        )
        draw.line(
            [
                (245, 590),
                (369, 472),
                (418, 525),
                (523, 415),
                (619, 535),
                (695, 465),
                (782, 590),
            ],
            fill=235,
            width=19,
            joint="curve",
        )
        draw.polygon(
            [(386, 575), (523, 415), (571, 477), (526, 454), (507, 505)], fill=225
        )
        for k in range(4):
            draw.line(
                [
                    (i, 581 + 32 * k + 13 * np.sin(i / 29))
                    for i in range(271 + 16 * k, 752 - 16 * k)
                ],
                width=11,
                fill=190,
            )
    else:
        for sign in (-1, 1):
            branch = []
            for t in np.linspace(-0.43, 1.07, 12):
                center = np.array([512 + sign * 249 * np.cos(t), 480 + 249 * np.sin(t)])
                branch.append(tuple(center))
                for side in (-1, 1):
                    a = t - 0.75 * side
                    vec = np.array([sign * np.sin(a), -np.cos(a)])
                    lat = np.array([vec[1], -vec[0]])
                    draw.polygon(
                        [
                            tuple(center + vec * u + lat * v)
                            for u, v in ((0, 0), (30, 11), (62, 0), (27, -9))
                        ],
                        fill=202,
                    )
            draw.line(branch, fill=201, width=7)
        draw.polygon(
            [
                (390, 369),
                (490, 286),
                (570, 286),
                (570, 617),
                (643, 631),
                (643, 666),
                (384, 666),
                (384, 631),
                (460, 617),
                (460, 368),
                (408, 404),
            ],
            fill=255,
        )
        draw.line([(482, 363), (482, 630)], fill=181, width=6)
    draw.text(
        (512, 753), "2026", 242, ImageFont.load_default(57), anchor="mm", stroke_width=2
    )
    height = gaussian_filter(np.asarray(stamp, dtype="f") / 255, 2.2)
    # Fine rose-engine lines are confined to the recessed field.
    wave = np.sin(0.38 * radius + 5 * np.sin(angle * 21))
    wave *= (radius > 40) & (radius < 325)
    rng = np.random.default_rng(99)
    brush = gaussian_filter(rng.normal(0, 1, x.shape), (0.22, 4.0))
    shade = 0.83 + 0.20 * height + 0.045 * wave * (1 - height) + 0.046 * brush
    shade -= 0.22 * np.clip(gaussian_filter(height, 7) - height, 0, 1)
    tone = [208, 216, 221] if reverse else [232, 177, 92]
    name = "coin_roll_reverse" if reverse else "coin_roll_obverse"
    surface_maps(
        name, shade[..., None] * tone, height + wave * 0.018 + brush * 0.016, 4.2
    )
    return name, height


def coin():
    """A 48-flat, 32 × 2.4 mm blank with 144 recessed reeds."""
    from scipy.ndimage import map_coordinates

    stage = layer()
    root = UsdGeom.Xform.Define(stage, "/Token").GetPrim()
    stage.SetDefaultPrim(root)
    rim = finish(root, "Edge", (0.84, 0.51, 0.18), 0.92, 0.27)
    n = 576
    t = np.arange(n) * (2 * np.pi / n)
    circle = np.column_stack((np.cos(t), np.sin(t)))
    corner = np.pi / 48
    # Sample the actual straight chord of each collision facet.
    border = 16 * np.cos(corner) / np.cos(t % (2 * corner) - corner)
    recess = 0.043 * (1 - np.cos(144 * t))
    rings, coords, materials = [], [], []

    def add(xy, z, uv, mat):
        rings.append(np.column_stack((xy, np.broadcast_to(z, n))))
        coords.append(uv)
        if len(rings) > 1:
            materials.append(mat)

    for sign in (-1, 1):
        name, relief = die(sign < 0)
        side = finish(
            root,
            name,
            (0.76, 0.53, 0.22),
            0.84,
            0.34,
            texture=name,
            normal=name + "_normal",
        )
        radial = np.linspace(0.16, 14.63, 112)
        if sign > 0:
            for z, inset in [
                (-1.2, 0.53),
                (-1.18, 0.24),
                (-1.04, 0.045),
                (-0.95, 0),
                (-0.84, 0),
                (-0.75, recess),
                (0.75, recess),
                (0.84, 0),
                (0.95, 0),
                (1.04, 0.045),
                (1.18, 0.24),
                (1.2, 0.53),
            ]:
                add(circle * (border - inset)[:, None], z, circle * 0.44 + 0.5, rim)
            radial = radial[::-1]
        for i, r in enumerate(radial):
            xy = circle * r
            uv = (
                0.5
                + xy @ np.array([[-0.30 * sign, 0.954], [-0.954 * sign, -0.30]]) / 32
            )
            u, v = uv.T
            h = map_coordinates(relief, [(1 - v) * 1024, u * 1024], order=1)
            add(xy, sign * (1.08 + h * 0.102), uv, rim if sign > 0 and i == 0 else side)
    points, faces = closed(rings)
    st = np.vstack((*coords, [0.5, 0.5], [0.5, 0.5]))
    model = mesh(root, "Medallion", points, faces, rim, st)
    strips = [materials[0]] + materials + [materials[-1]]
    sizes = [n] + [2 * n] * len(materials) + [n]
    api = UsdShade.MaterialBindingAPI(model.GetPrim())
    for paint in dict.fromkeys(strips):
        indices = np.flatnonzero(np.repeat([m == paint for m in strips], sizes)).astype(
            "i"
        )
        subset = api.CreateMaterialBindSubset(
            paint.GetPrim().GetName(), Vt.IntArray.FromNumpy(indices)
        )
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(paint)
    api.SetMaterialBindSubsetsFamilyType("partition")
    stage.GetRootLayer().Export(str(MODELS / "coin_roll.usdc"))


def pen():
    """A turned barrel, flush weight collars and diamond-cut silicone grips."""
    view = layer()
    root = UsdGeom.Xform.Define(view, "/Object").GetPrim()
    view.SetDefaultPrim(root)
    ink = (17, 53, 61)
    white = (227, 230, 222)
    decal = Image.new("RGB", (1024, 1024), white)
    draw = ImageDraw.Draw(decal)
    draw.text(
        (385, 512),
        "A X I S",
        ink,
        ImageFont.load_default(122),
        anchor="mm",
        stroke_width=3,
    )
    draw.rounded_rectangle((606, 447, 835, 577), 20, outline=ink, width=8)
    draw.text((721, 512), "238", ink, ImageFont.load_default(83), anchor="mm")
    decal.save(TEXTURES / "pen_spin_print.png")
    mat = {
        "barrel": finish(root, "Ivory", (0.77, 0.80, 0.74), 0.11, 0.33),
        "print": finish(
            root, "Print", (0.77, 0.80, 0.74), 0.11, 0.33, texture="pen_spin_print"
        ),
        "dark": finish(root, "Seal", (0.011, 0.022, 0.030), 0.12, 0.57),
        "steel": finish(root, "Steel", (0.61, 0.68, 0.71), 0.91, 0.21),
        "gold": finish(root, "Brass", (0.85, 0.52, 0.20), 0.90, 0.23),
        "blue": finish(root, "Petrol", (0.009, 0.20, 0.21), 0.0, 0.66),
        "red": finish(root, "Vermilion", (0.72, 0.095, 0.047), 0.0, 0.66),
    }
    # Each pair gives the end of a band and the local section radius.
    bands = [
        (0, 5, "barrel"),
        (0.38, 5, "dark"),
        (1.3, 5, "gold"),
        (1.7, 5, "dark"),
        (12, 5, "barrel"),
        (44, 5, "print"),
        (69, 5, "barrel"),
        (69.6, 5, "gold"),
        (71, 5, "barrel"),
        (73.1, 5, "dark"),
        (73.35, 4.92, "dark"),
        (73.6, 5, "steel"),
        (76, 5, "steel"),
        (76.25, 4.91, "steel"),
        (77, 4.91, "dark"),
        (77.25, 5, "grip"),
        (79, 5, "grip"),
    ]
    bands.extend((float(x), 5, "knurl") for x in np.linspace(79, 102, 139)[1:])
    for i in range(3):
        x = 102 + i * 1.7
        bands.extend(
            [
                (x + 0.95, 5, "grip"),
                (x + 1.15, 4.84, "grip"),
                (x + 1.45, 4.84, "dark"),
                (x + 1.7, 5, "grip"),
            ]
        )
    bands.extend(
        [
            (108, 5, "grip"),
            (108.2, 4.86, "dark"),
            (108.45, 5, "gold"),
            (109.9, 5, "gold"),
            (110.1, 4.92, "gold"),
            (110.32, 5, "steel"),
            (113.45, 5, "steel"),
            (113.7, 4.86, "steel"),
            (114, 5, "dark"),
        ]
    )
    for phi in np.linspace(0, np.pi / 2, 16)[1:-1]:
        bands.append(
            (114 + 5 * np.sin(phi), 5 * np.cos(phi), "dark" if phi < 0.48 else "steel")
        )
    sections = [
        (-x, r, bands[i + 1][2] if i + 1 < len(bands) else "steel")
        for i, (x, r, _) in reversed(list(enumerate(bands)))
        if x
    ] + bands
    sections[len(bands) - 1] = (0, 5, "dark")
    t = np.arange(112) * (2 * np.pi / 112)
    rings, strips = [], []
    for x, radius, key in sections:
        if key == "knurl":
            phase = 2 * np.pi * (abs(x) - 79) * 15 / 23
            ridge = np.maximum(np.cos(20 * t + phase), np.cos(20 * t - phase))
            radius -= 0.088 * np.clip(2.1 * (ridge - 0.45), 0, 1)
        rings.append(
            np.column_stack((t * 0 + x, radius * np.cos(t), radius * np.sin(t)))
        )
        strips.append(("blue" if x < 0 else "red") if key in ("grip", "knurl") else key)
    pts, faces = closed(rings, lo=[-119, 0, 0], hi=[119, 0, 0])
    x, y, z = pts[faces].transpose(2, 0, 1)
    u = (0.444 - np.arctan2(z, y) / (2 * np.pi)) % 1
    u[(np.ptp(u, axis=1) > 0.5)[:, None] & (u < 0.5)] += 1
    uv = np.stack((np.where(x > 0, (x - 12) / 32, (x + 44) / 32), u), axis=2)
    body = mesh(root, "VisualMesh", pts, faces, mat["barrel"], uv)
    api = UsdShade.MaterialBindingAPI(body.GetPrim())
    face_keys = np.repeat(strips + ["steel"], [112] + [224] * (len(strips) - 1) + [112])
    for key, material in mat.items():
        indices = np.flatnonzero(face_keys == key).astype("i")
        subset = api.CreateMaterialBindSubset(key, Vt.IntArray.FromNumpy(indices))
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
    api.SetMaterialBindSubsetsFamilyType("partition")
    view.GetRootLayer().Export(str(MODELS / "revo3_penspin_plain_pen_238mm.usdc"))


if __name__ == "__main__":
    keyboard()
    beanbag()
    coin()
    pen()
