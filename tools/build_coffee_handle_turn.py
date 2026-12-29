"""Build the espresso machine and its removable three-ear filter in millimetres.

The model is in the studio frame. Looking down, positive angles turn the
handle from -Y towards +X. The filter origin is on the lug bearing plane.
Run this script with usd-core and the project's NumPy, SciPy, Pillow and trimesh.
"""

from itertools import pairwise
from math import cos, pi, radians, sin
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).resolve().parents[1] / "src/revobench"
PIVOT = (35, 550, 1092.5)
FILTER = "/root/E_portafilter_4"
OPEN = 50
LUG_HALF = 9
SLOT_HALF = 13

# Linear display colour, metallic, roughness. Texture coordinates below
# refer to the printed dial, screens, moulded diamond grip and buttons.
FINISH = {
    "enamel": ((0.025, 0.064, 0.072), 0.32, 0.29),
    "slate": ((0.043, 0.052, 0.062), 0.42, 0.34),
    "ebony": ((0.012, 0.016, 0.021), 0.12, 0.43),
    "steel": ((0.61, 0.66, 0.69), 0.92, 0.27),
    "chrome": ((0.74, 0.78, 0.81), 0.96, 0.16),
    "brass": ((0.76, 0.43, 0.16), 0.86, 0.26),
    "mint": ((0.07, 0.97, 0.62), 0.06, 0.26),
    "amber": ((1.0, 0.29, 0.036), 0.05, 0.25),
    "ivory": ((0.94, 0.91, 0.78), 0.12, 0.36),
    "dial": ((0.88, 0.85, 0.74), 0.04, 0.37),
    "screen": ((0.44, 0.48, 0.51), 0.80, 0.34),
    "grip": ((0.022, 0.029, 0.037), 0.04, 0.56),
    "button": ((0.021, 0.029, 0.035), 0.12, 0.33),
    "brushed": ((0.53, 0.58, 0.61), 0.89, 0.36),
}
TILES = {
    "dial": (0, 0, 1024, 1024),
    "screen": (1024, 0, 1024, 1024),
    "grip": (0, 1024, 1024, 1024),
    "single": (1024, 1024, 512, 512),
    "double": (1536, 1024, 512, 512),
    "brushed": (1024, 1536, 1024, 512),
}


def artwork():
    atlas = Image.new("RGB", (2048, 2048), "#ede8d8")
    draw = ImageDraw.Draw(atlas)
    ink = "#152932"
    for i in range(61):
        a = radians(145 + 250 * i / 60)
        color = "#c25327" if i >= 48 else "#128275" if 32 <= i <= 40 else ink

        def at(radius, theta=a):
            return (512 + radius * cos(theta), 512 + radius * sin(theta))

        draw.line((at(396 if i % 4 else 367), at(435)), color, 5 if i % 4 else 11)
        if i % 12 == 0:
            draw.text(
                at(304), str(i // 4), ink, ImageFont.load_default(74), anchor="mm"
            )
    for y, label, size in [(379, "BAR", 46), (705, "ESPRESSO", 50)]:
        draw.text((512, y), label, ink, ImageFont.load_default(size), anchor="mm")
    draw.rectangle((1024, 0, 2047, 1023), "#bbc0c3")
    for y in range(24, 1024, 31):
        for x in range(1040 + 17 * (y % 2), 2044, 35):
            if (x - 1536) ** 2 + (y - 512) ** 2 < 468**2:
                draw.ellipse((x - 7, y - 6, x + 7, y + 9), fill="#e0e5ea")
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="#30333a")
    for i in range(2):
        left = 1024 + i * 512
        draw.rectangle((left, 1024, left + 511, 1535), "#202930")
        for x in [left + 244] if not i else [left + 167, left + 325]:
            w = 90 if not i else 55
            draw.arc((x + w - 30, 1237, x + w + 41, 1305), -90, 90, "white", 12)
            draw.rounded_rectangle(
                (x - w, 1220, x + w, 1335), 28, outline="white", width=13
            )
            draw.line((x - w - 10, 1356, x + w + 10, 1356), "white", 12)
    y, x = np.indices((1024, 1024))
    pattern = np.cos(pi * x / 8) + np.cos(pi * y / 8)
    grain = np.random.default_rng(58)
    knurl = (
        38 + (np.abs(pattern) > 0.4) * 10 + 5 * np.sin(pi * y / 8) * np.sign(pattern)
    )
    knurl += grain.normal(0, 1.9, knurl.shape)
    atlas.paste(
        Image.fromarray((knurl[..., None] + [-6, 0, 4]).astype("uint8")), (0, 1024)
    )
    grain_map = np.array(
        [
            np.interp(np.linspace(0, 8, 1024), np.arange(9), row)
            for row in grain.normal(0, 5, (512, 9))
        ]
    )
    atlas.paste(
        Image.fromarray((grain_map[..., None] + [185, 192, 197]).astype("uint8")),
        (1024, 1536),
    )
    atlas.save(ASSETS / "textures/coffee_handle_turn.png")


def make_materials(stage):
    for name, (rgb, metal, rough) in FINISH.items():
        mat = UsdShade.Material.Define(stage, "/root/Looks/" + name)
        path = str(mat.GetPath())
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        t = Sdf.ValueTypeNames
        color = shader.CreateInput("diffuseColor", t.Color3f)
        color.Set(Gf.Vec3f(*rgb))
        shader.CreateInput("metallic", t.Float).Set(metal)
        shader.CreateInput("roughness", t.Float).Set(rough)
        if name in ("mint", "amber"):
            shader.CreateInput("emissiveColor", t.Color3f).Set(Gf.Vec3f(*rgb) * 0.4)
        if name in TILES or name == "button":
            reader = UsdShade.Shader.Define(stage, path + "/ST")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", t.String).Set("st")
            tex = UsdShade.Shader.Define(stage, path + "/Print")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", t.Asset).Set(
                Sdf.AssetPath("../textures/coffee_handle_turn.png")
            )
            tex.CreateInput("sourceColorSpace", t.Token).Set("sRGB")
            tex.CreateInput("st", t.Float2).ConnectToSource(
                reader.CreateOutput("result", t.Float2)
            )
            color.ConnectToSource(tex.CreateOutput("rgb", t.Float3))
        mat.CreateSurfaceOutput().ConnectToSource(
            shader.CreateOutput("surface", t.Token)
        )


def group(parent, name, xyz=(0, 0, 0), angles=(0, 0, 0)):
    path = parent.GetPath().AppendChild(name)
    node = UsdGeom.Xform.Define(parent.GetStage(), path)
    node.AddTranslateOp().Set(Gf.Vec3d(*xyz) * 0.001)
    node.AddOrientOp().Set(
        Gf.Quatf(
            *np.roll(Rotation.from_euler("xyz", angles, degrees=True).as_quat(), 1)
        )
    )
    return node.GetPrim()


def solid(parent, name, finish, points, *, fillet=None, tile=None):
    """One closed convex solid, with outward winding even on the inner wall."""
    points = np.asarray(points, dtype=float)
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    normal = hull.equations[:, :3]
    flip = (np.cross(b - a, c - a) * normal).sum(axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    points = points[hull.vertices]
    faces = np.searchsorted(hull.vertices, faces)
    mesh = UsdGeom.Mesh.Define(parent.GetStage(), parent.GetPath().AppendChild(name))
    # Keep the cooker's absolute vertex tolerance small relative to thin
    # plates and chamfers. The same mm-to-m transform applies in both stages.
    mesh.AddScaleOp().Set(Gf.Vec3f(0.001))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype("f")))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype("i")))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([FINISH[finish][0]])
    mat = UsdShade.Material.Get(parent.GetStage(), "/root/Looks/" + finish)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    # Cylinders, the sectors of a ring and the rounded corners of a panel
    # share radial normals. Keep flat end caps and bearing surfaces sharp.
    if fillet is not None:
        n = normal.copy().repeat(3, axis=0)
        xy = points[faces.ravel(), :2]
        xy -= np.clip(xy, -np.array(fillet), fillet)
        unit = xy / np.maximum(np.linalg.norm(xy, axis=1, keepdims=True), 1e-9)
        dot = (unit * n[:, :2]).sum(axis=1)
        slope = np.linalg.norm(n[:, :2], axis=1)
        mask = abs(dot) > 0.94 * slope
        n[mask, :2] = unit[mask] * (np.sign(dot) * slope)[mask, None]
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n.astype("f")))
        mesh.SetNormalsInterpolation("faceVarying")

    tile = tile or finish
    if tile in TILES:
        x, y, z = points[faces.ravel()].T
        if tile == "grip":
            u = 0.03 + (z - 55) / 144
            v = (np.arctan2(y, x) / (2 * pi)).reshape(-1, 3)
            v[(np.ptp(v, axis=1) > 0.5)[:, None] & (v < 0)] += 1
            v = 0.04 + (v.ravel() + 0.5) * 0.88
            u, v = v, u
        elif tile == "brushed":
            u = 0.5 + 0.48 * x / abs(x).max()
            v = 0.5 + 0.48 * y / abs(y).max()
        else:
            u, v = 0.5 + 0.49 * np.array([x, y]) / abs(x).max()
        left, top, width, height = TILES[tile]
        st = (
            np.column_stack((left + u * width, 2048 - top - height + v * height)) / 2048
        )
        uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
        )
        uv.Set(Vt.Vec2fArray.FromNumpy(st.astype("f")))


def turn(parent, name, finish, profile, n=28, **kwargs):
    # Keep each cooked hull below the vertex budget. The ends of large
    # half-cylinders meet on the diameter without filling any recess.
    arcs = (
        [np.arange(n)] if n <= 28 else [np.arange(n // 2 + 1) + i for i in (0, n // 2)]
    )
    for i, (lo, hi) in enumerate(pairwise(profile)):
        for j, arc in enumerate(arcs):
            points = [
                (r * cos(a), r * sin(a), z)
                for z, r in (lo, hi)
                for a in arc * (2 * pi / n)
            ]
            label = name if i == j == 0 else f"{name}_{i}_{j}"
            solid(parent, label, finish, points, fillet=(0, 0), **kwargs)


def slab(parent, name, finish, size, radius, bevel=1):
    x, y, z = np.array(size) / 2
    # Split wide panels through their centre, so even the bevels belong
    # to deep solids, with one corner arc per hull.
    corners = []
    for u, v in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:
        points = []
        for h, shrink in [(-z, bevel), (-z + bevel, 0), (z - bevel, 0), (z, bevel)]:
            if radius >= 4:
                points.extend(
                    [(0, 0, h), (u * (x - shrink), 0, h), (0, v * (y - shrink), h)]
                )
            for a in np.linspace(0, pi / 2, 9 if radius >= 4 else 3):
                points.append(
                    (
                        u * (x - radius + (radius - shrink) * cos(a)),
                        v * (y - radius + (radius - shrink) * sin(a)),
                        h,
                    )
                )
        corners.append(points)
    for i, part in enumerate(corners if radius >= 4 else [np.vstack(corners)]):
        solid(
            parent,
            name if i == 0 else f"{name}_{i}",
            finish,
            part,
            fillet=(x - radius, y - radius),
        )


def sector(parent, name, finish, a, b, profile, end=None):
    points = [
        (r * sin(radians(t)), -r * cos(radians(t)), z)
        for t, edge in ((a, profile), (b, end or profile))
        for z, r in edge
    ]
    solid(parent, name, finish, points, fillet=(0, 0))


def ring(parent, name, finish, profile, count=36):
    da = 360 / count
    for i in range(count):
        sector(parent, f"{name}_{i:02d}", finish, i * da, (i + 1) * da, profile)


def grouphead(body):
    head = group(body, "Grouphead")
    turn(head, "Flange", "chrome", [(43, 50), (47, 57), (54, 57), (56, 55)], n=48)
    turn(head, "Barrel", "steel", [(30, 44), (43, 44)], n=48)
    turn(head, "Gasket", "ebony", [(27, 47), (30, 47)], n=48)
    turn(head, "Shoulder", "chrome", [(23, 50), (25, 50), (27, 48)], n=48)
    turn(head, "IndexBand", "ebony", [(10, 49.5), (23, 49.5)], n=48)
    turn(head, "Trim", "brass", [(8.8, 50), (10, 50)], n=48)
    turn(head, "Ceiling", "steel", [(7.5, 43), (8.8, 43)], n=48)
    turn(head, "Shower", "screen", [(6.9, 26.5), (7.5, 26.5)], n=48)
    turn(head, "Screw", "chrome", [(5.8, 3), (6.9, 4)], n=20)
    ring(
        head,
        "Collar",
        "steel",
        [(-8, 43), (-8, 48), (-6, 50), (8.8, 50), (8.8, 43)],
        48,
    )
    for i, (angle, color) in enumerate([(0, "mint"), (OPEN, "amber")]):
        mark = group(head, ("Locked", "Insert")[i], angles=(0, 0, angle))
        face = group(mark, "Index", (0, -49, 16.5), (90, 0, 0))
        turn(face, "Dot", color, [(0, 4), (1.1, 4), (1.5, 3.6)], n=24)
        if i:
            turn(face, "Centre", "ebony", [(1.5, 2.0), (2, 2.0)], n=20)
        slab(
            group(mark, "Line", (0, -50, 1)),
            "Stripe",
            color,
            (2.2, 1.1, 12),
            0.39,
            0.25,
        )
    for angle in range(10, OPEN, 10):
        mark = group(head, f"Scale_{angle}", angles=(0, 0, angle))
        slab(group(mark, "Tick", (0, -49.4, 14)), "Bar", "ivory", (1.3, 1, 4), 0.4, 0.2)

    # Viewed from the filter, the open sector is 37..63 degrees. A lug
    # slides up the ramp to a level bearing land, then meets a solid stop.
    def edge(h):
        return [(-8, 35.5), (-8, 43.1), (h, 43.1), (h, 34.5), (-7, 34.5)]

    for i in range(3):
        track = group(head, f"Track_{i}", angles=(0, 0, 120 * i))
        cuts = np.linspace(OPEN + SLOT_HALF - 120, -10, 7)
        for k, (a, b) in enumerate(pairwise(cuts)):
            sector(track, f"Stop_{k}", "brass", a, b, edge(7.5))
        for k in range(2):
            sector(track, f"Land_{k}", "brass", -10 + k * 10, k * 10, edge(0))
        cuts = np.linspace(10, OPEN - SLOT_HALF, 4)
        for k, (a, b) in enumerate(pairwise(cuts)):
            sector(
                track, f"Ramp_{k}", "brass", a, b, edge(-0.4 * k), edge(-0.4 * (k + 1))
            )


def portafilter(root):
    basket = group(root, "Basket")
    ring(
        basket,
        "Rim",
        "chrome",
        [(-12, 29), (-12, 32.2), (4.6, 32.2), (5.3, 31.5), (5.3, 29.5), (4.8, 29)],
    )
    ring(basket, "Wall", "steel", [(-24, 28), (-24, 31.6), (-12, 32.2), (-12, 29)])
    ring(
        basket,
        "Shoulder",
        "chrome",
        [(-30, 21), (-30, 25), (-28, 28.8), (-24, 31.6), (-24, 28)],
    )
    turn(basket, "Floor", "steel", [(-33.5, 18), (-32, 23), (-30, 25)], n=36)
    turn(basket, "FilterPlate", "screen", [(-30, 21), (-29.2, 21)], n=36)
    for i in range(3):
        angle = 120 * i
        sector(
            root,
            f"Lug_{i}",
            "steel",
            angle - LUG_HALF,
            angle + LUG_HALF,
            [(0, 32), (0, 40), (0.5, 40.5), (4.3, 40.5), (4.8, 40), (4.8, 32)],
        )

    spout = group(root, "Spout")
    turn(spout, "Boss", "chrome", [(-39, 8), (-36, 10), (-33.5, 10)])
    for i, sign in enumerate((-1, 1)):
        arm = group(spout, f"Branch_{i}", (sign * 7.7, 0, -42.3), (0, -sign * 65, 0))
        turn(arm, "Pipe", "chrome", [(-9.5, 5), (-7, 6.2), (9, 6.2)], n=24)
        tip = group(spout, f"Tip_{i}", (sign * 15.5, 0, -46))
        turn(tip, "Nozzle", "steel", [(-4, 6), (1, 6), (4, 3.5)], n=24)
        ring(
            tip,
            "Outlet",
            "chrome",
            [(-8, 3.6), (-8, 5.3), (-6, 6), (-4, 6), (-4, 3.6)],
            16,
        )

    # The grip clears the entire bottom edge of the receiver at all angles.
    shaft = group(root, "Handle", (0, 0, -23.5), (90, 0, 0))
    turn(shaft, "Socket", "steel", [(30, 10.8), (36, 10.8), (46, 8.5)])
    turn(shaft, "Ferrule", "chrome", [(46, 8.5), (50, 11.6), (53, 11.6)])
    turn(shaft, "Spacer", "brass", [(53, 11.6), (55, 11.6)])
    # Each adjacent pair shares a ring. No encompassing shaft through the waist.
    radii = [
        (55, 11.6),
        (59, 11.9),
        (64, 11.3),
        (78, 10.2),
        (96, 10.4),
        (132, 11.3),
        (150, 11.5),
        (166, 11.2),
        (176, 11.65),
        (181, 12),
        (185, 11.7),
        (189, 10),
    ]
    for i, (a, b) in enumerate(pairwise(radii)):
        turn(shaft, f"Grip_{i:02d}", "grip", [a, b])
    turn(shaft, "EndCap", "brass", [(189, 9.6), (190, 8.7)])
    turn(shaft, "Plug", "ebony", [(190, 7.2), (191, 6.3)])
    solid(
        root,
        "Pointer",
        "ebony",
        [
            (x, y, z)
            for z in (-12.5, -11.4)
            for x, y in [(0, -50), (-2.5, -54.8), (2.5, -54.8)]
        ],
    )


def fascia(body):
    panel = group(body, "Panel", (0, -78, 104), (90, 0, 0))
    slab(panel, "Face", "brushed", (302, 83, 7), 15, 1.5)
    gauge = group(panel, "Manometer", (0, 0, 3.5))
    turn(gauge, "Bezel", "chrome", [(0, 32), (4, 32), (7, 29)], n=40)
    turn(gauge, "Flange", "brass", [(7, 28.7), (8, 28.7)], n=48)
    turn(gauge, "Dial", "dial", [(8, 27.2), (8.6, 27.2)], n=48)
    needle = group(gauge, "Needle", (0, 0, 8.6), (0, 0, 215))
    solid(
        needle,
        "Hand",
        "amber",
        [(x, y, z) for z in (0, 0.7) for x, y in [(-6, -1.3), (22, 0), (-6, 1.3)]],
    )
    turn(gauge, "Hub", "slate", [(9.3, 3.5), (10.5, 3)])
    for i, x in enumerate((61, 108)):
        key = group(panel, f"Brew_{i}", (x, 0, 3.5))
        turn(key, "ButtonRim", "chrome", [(0, 18), (4, 18), (6, 16)])
        turn(key, "LightRing", "mint", [(6, 15.5), (7, 15.5)])
        turn(
            key,
            "Cap",
            "button",
            [(7, 14), (9.5, 14), (10.5, 13)],
            tile=("single", "double")[i],
        )
    knob = group(panel, "SteamControl", (-96, 0, 3.5))
    turn(knob, "Socket", "chrome", [(0, 30), (4, 29), (6, 27)])
    turn(knob, "Collar", "brass", [(6, 25), (8, 25)])
    turn(knob, "Wheel", "slate", [(8, 23), (30, 23), (32, 21)])
    turn(knob, "Cap", "ebony", [(32, 20), (33, 19)])
    for i in range(24):
        line = group(knob, f"Knurl_{i}", angles=(0, 0, 15 * i))
        turn(
            group(line, "Rib", (22.6, 0, 0)),
            "Flute",
            "ebony",
            [(10, 1.5), (29, 1.5)],
            n=10,
        )
    slab(group(knob, "Index", (0, 14, 33)), "Stripe", "ivory", (2, 10, 1.2), 0.8, 0.2)
    for i, angle in enumerate(range(-60, 61, 15)):
        mark = group(knob, f"Scale_{i}", angles=(0, 0, angle))
        slab(
            group(mark, "Tick", (0, 33, 0)), "Mark", "slate", (1.5, 4.5, 1.2), 0.6, 0.3
        )


def housing(body):
    # The feet sit on the 822.5 mm studio work surface.
    for i, x in enumerate((-130, 130)):
        for j, y in enumerate((-76, 225)):
            foot = group(body, f"Foot_{i}_{j}", (x, y, -270))
            turn(foot, "Pad", "ebony", [(0, 15), (3, 18), (6, 18)])
            turn(foot, "Leg", "chrome", [(6, 18), (13, 18), (16, 16)])
    slab(group(body, "Plinth", (0, 77, -241)), "Base", "enamel", (326, 378, 26), 29, 4)
    slab(group(body, "Tower", (0, 182, -86)), "Back", "enamel", (319, 165, 284), 32, 5)
    slab(
        group(body, "Liner", (0, 98, -87), (90, 0, 0)),
        "Backsplash",
        "brushed",
        (258, 282, 6),
        11,
        1.5,
    )
    for i, sign in enumerate((-1, 1)):
        flank = group(body, f"Side_{i}", (sign * 159, 182, -85), (90, 0, sign * 90))
        slab(flank, "Panel", "slate", (102, 247, 5), 14, 1.2)
        for j in range(7):
            slit = group(flank, f"Vent_{j}", (0, 18 + j * 10, 2.6))
            slab(slit, "Louvre", "ebony", (76, 4.7, 2.1), 2.2, 0.8)
    tray = group(body, "DripTray", (0, -6, -228))
    slab(group(tray, "Basin", (0, 0, 6)), "Edge", "chrome", (308, 204, 12), 22, 2.5)
    slab(group(tray, "Well", (0, 0, 13)), "Drain", "ebony", (291, 187, 3), 14, 0.65)
    for i in range(28):
        bar = group(tray, f"Grille_{i:02d}", ((i - 13.5) * 10, 0, 16))
        slab(bar, "Slat", "steel", (6, 174, 3), 2.9, 0.72)
    slab(group(body, "Apron", (0, 95, 59)), "Rim", "chrome", (326, 337, 8), 29, 2)
    slab(group(body, "Hood", (0, 94, 105)), "Case", "enamel", (332, 344, 88), 31, 5)
    slab(group(body, "Lip", (0, 94, 150)), "Trim", "brass", (328, 339, 4), 30, 1)
    slab(group(body, "Lid", (0, 94, 156)), "Cover", "enamel", (330, 341, 9), 31, 2)
    slab(group(body, "Warmer", (0, 94, 161)), "Plate", "steel", (290, 297, 3), 20, 1)
    for i in range(13):
        strip = group(body, f"Groove_{i}", (0, -32 + i * 21, 163))
        slab(strip, "Rib", "slate", (252, 4, 3), 1.9, 0.55)
    for i, x in enumerate((-149, 149)):
        rail = group(body, f"Rail_{i}", (x, 96, 160))
        for j, y in enumerate((-121, 121)):
            turn(
                group(rail, f"Post_{j}", (0, y, 0)),
                "Pillar",
                "chrome",
                [(0, 4), (22, 4)],
            )
        turn(
            group(rail, "Run", (0, 0, 22), (90, 0, 0)),
            "Bar",
            "chrome",
            [(-125, 4), (125, 4)],
        )
    fascia(body)
    wand = group(body, "SteamWand", (-119, -22, 0))
    turn(wand, "Swivel", "chrome", [(32, 9), (39, 16), (50, 16)])
    turn(wand, "Mount", "chrome", [(50, 16), (55, 20)])
    tube = group(wand, "Elbow", (0, 0, 36), (-15, 18, 0))
    turn(tube, "Tube", "steel", [(-146, 5), (0, 5)])
    turn(tube, "Insulator", "ebony", [(-94, 7), (-92, 9), (-52, 9), (-50, 7)])
    nozzle = group(wand, "Tail", (-42.7, -37, -95.4))
    turn(nozzle, "Bend", "steel", [(-6, 5), (0, 5.3), (4, 4.7)])
    turn(nozzle, "Pipe", "chrome", [(-63, 5), (2, 5)])
    turn(nozzle, "Band", "brass", [(-67, 7), (-63, 7)])
    turn(nozzle, "Tip", "steel", [(-81, 4), (-75, 7), (-67, 7)])


def mass_properties(body):
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(body).GetInverse()
    parts = []
    for prim in Usd.PrimRange(body):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        transform = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
        xyz = (
            np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3]
            + transform[3, :3]
        )
        triangles = xyz[
            np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        ]
        finish = (
            UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath().name
        )
        density = {"grip": 1080, "ebony": 1130, "brass": 8500}.get(finish, 7900)
        parts.append(trimesh.triangles.mass_properties(triangles, density=density))
    mass = sum(p.mass for p in parts)
    center = sum(p.mass * p.center_mass for p in parts) / mass
    inertia = np.zeros((3, 3))
    for p in parts:
        d = p.center_mass - center
        inertia += p.inertia + p.mass * ((d @ d) * np.eye(3) - np.outer(d, d))
    values, axes = np.linalg.eigh(inertia)
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    quat = np.roll(Rotation.from_matrix(axes).as_quat(), 1)
    return mass, Gf.Vec3f(*center), Gf.Vec3f(*values), Gf.Quatf(*quat)


def physx(prim, api, name, value):
    prim.AddAppliedSchema(f"Physx{api}API")
    t = Sdf.ValueTypeNames
    kind = {bool: t.Bool, int: t.Int, float: t.Float}[type(value)]
    prim.CreateAttribute(f"physx{api}:{name}", kind, custom=False).Set(value)


def physics(model):
    sim = layer()
    materials = {}
    for name, static, dynamic in [("Metal", 0.25, 0.20), ("Grip", 0.95, 0.85)]:
        mat = UsdShade.Material.Define(sim, "/root/Physics/" + name)
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(dynamic)
        api.CreateRestitutionAttr(0.0)
        materials[name] = mat
    for prim in model.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        shape = sim.OverridePrim(prim.GetPath())
        UsdPhysics.CollisionAPI.Apply(shape).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(shape).CreateApproximationAttr("convexHull")
        physx(shape, "Collision", "contactOffset", 0.00025)
        physx(shape, "Collision", "restOffset", 0.0)
        physx(shape, "ConvexHullCollision", "hullVertexLimit", 64)
        physx(shape, "ConvexHullCollision", "minThickness", 0.00025)
        key = "Grip" if prim.GetName().startswith("Grip_") else "Metal"
        UsdShade.MaterialBindingAPI.Apply(shape).Bind(
            materials[key], materialPurpose="physics"
        )
    body = sim.OverridePrim(FILTER)
    rigid = UsdPhysics.RigidBodyAPI.Apply(body)
    rigid.CreateRigidBodyEnabledAttr(True)
    rigid.CreateKinematicEnabledAttr(False)
    physx(body, "RigidBody", "disableGravity", False)
    physx(body, "RigidBody", "sleepThreshold", 0.0)
    physx(body, "ContactReport", "threshold", 0.0)
    mass, center, inertia, quat = mass_properties(model.GetPrimAtPath(FILTER))
    api = UsdPhysics.MassAPI.Apply(body)
    api.CreateMassAttr(float(mass))
    api.CreateCenterOfMassAttr(center)
    api.CreateDiagonalInertiaAttr(inertia)
    api.CreatePrincipalAxesAttr(quat)
    print(f"Mass {mass:.6f} kg, CoM {center} m, principal moments {inertia} kg m^2")
    # Compose the very same meshes in the physics layer, including the fixed
    # housing. No duplicate geometry or second copy of the placement transform.
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    out.GetPrimAtPath("/root").referenceList.prependedItems = [
        Sdf.Reference("./coffee_machine.usdc")
    ]
    out.Export(str(ASSETS / "models/coffee_handle_turn_physics.usdc"))


def layer():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/root").GetPrim())
    return stage


def main():
    artwork()
    model = layer()
    make_materials(model)
    root = model.GetDefaultPrim()
    body = group(root, "E_body_3", PIVOT)
    housing(body)
    grouphead(body)
    portafilter(group(root, "E_portafilter_4", (PIVOT[0], PIVOT[1], PIVOT[2] + 0.25)))
    model.GetRootLayer().Export(str(ASSETS / "models/coffee_machine.usdc"))
    physics(model)


if __name__ == "__main__":
    main()
