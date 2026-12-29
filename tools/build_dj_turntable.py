"""Build a passive scratch deck and mixer. Dimensions in mm, inertias in SI."""

from itertools import product
from math import cos, pi, sin
from pathlib import Path

import numpy as np
import trimesh
from build_coffee_handle_turn import physx
from build_common import layer, mm, xform
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).resolve().parents[1] / "src/revobench"
ROOT = "/DJConsole"
ORIGIN = (0, 440, 822.5)
# Linear colour, metalness, roughness.
FINISH = {
    "graphite": ((0.033, 0.042, 0.055), 0.65, 0.33),
    "deck": ((0.061, 0.072, 0.089), 0.56, 0.36),
    "mixer": ((0.061, 0.072, 0.089), 0.56, 0.36),
    "vinyl": ((0.012, 0.013, 0.016), 0.08, 0.29),
    "strobe": ((0.16, 0.18, 0.21), 0.77, 0.32),
    "alloy": ((0.52, 0.58, 0.63), 0.87, 0.29),
    "bright": ((0.71, 0.76, 0.80), 0.95, 0.17),
    "rubber": ((0.008, 0.011, 0.015), 0.02, 0.57),
    "acetal": ((0.019, 0.026, 0.039), 0.12, 0.38),
    "amber": ((1.0, 0.29, 0.043), 0.08, 0.36),
    "white": ((0.83, 0.89, 0.91), 0.06, 0.35),
    "ice": ((0.033, 0.83, 0.88), 0.06, 0.34),
}
PAD_COLORS = [(0.032, 0.51, 0.58), (1, 0.235, 0.087), (0.92, 0.52, 0.056), (0.25, 0.31, 0.74)]
for i, color in enumerate(PAD_COLORS):
    FINISH[f"pad_{i}"] = (color, 0.02, 0.55)
    FINISH[f"light_{i}"] = (color, 0.02, 0.29)


def artwork():
    """One print atlas: groove bands, cue sticker, silk screens and platter dots."""
    rng = np.random.default_rng(45)
    atlas = Image.new("RGB", (3072, 3072), "#141924")
    y, x = np.indices((1536, 1536)) - 768
    radius = np.hypot(x, y)
    # Inter-track gaps interrupt the spiral. Broad bands remain visible at PiP scale.
    phase = 2 * pi * radius / 4.5 + np.arctan2(y, x)
    level = 28 + 7 * np.cos(phase) + 3 * np.sin(radius / 19)
    for r in (260, 343, 441, 575, 690, 743):
        level += 13 * np.exp(-(((radius - r) / 4) ** 2))
    atlas.paste(Image.fromarray((level[..., None] + [-3, 1, 8]).astype("uint8")))
    for i, base in enumerate(([70, 78, 89], [58, 66, 77])):
        grain = np.array(
            [
                np.interp(np.linspace(0, 8, 1536), np.arange(9), row)
                for row in rng.normal(0, 4, (1536, 9))
            ]
        )
        atlas.paste(Image.fromarray((grain[..., None] + base).astype("uint8")), (1536, 1536 * i))
    draw = ImageDraw.Draw(atlas)
    ink, white, orange, ice = "#131c24", "#f5efe2", "#ff622f", "#54f0e3"

    def text(x, y, label, size, color=white):
        draw.text((x, y), label, color, ImageFont.load_default(size), anchor="mm")

    for r, fill in [(244, ink), (231, white), (224, orange), (65, ink)]:
        draw.ellipse((768 - r, 768 - r, 768 + r, 768 + r), fill)
    draw.pieslice((544, 544, 992, 992), 14, 166, fill=ink)
    text(768, 651, "SIDE   A", 55, ink)
    text(768, 905, "STEREO     /     33", 26)
    draw.arc((570, 570, 966, 966), 43, 137, white, 3)
    # One unambiguous, eccentric strip of cue tape fixed to the rotating record.
    draw.polygon([(710, 89), (805, 89), (792, 462), (752, 496), (716, 462)], fill=white)
    draw.polygon([(710, 89), (805, 89), (800, 234), (712, 234)], fill=orange)
    for t in range(3):
        draw.line((728, 256 + t * 16, 785, 256 + t * 16), ink, 6)
    # Concentric strobe markings on the turned aluminium platter.
    for r, count, width in [(693, 96, 11), (719, 128, 8), (741, 96, 13)]:
        for i in range(count):
            angle = 2 * pi * i / count
            x, y = 768 + r * cos(angle), 2304 + r * sin(angle)
            draw.ellipse((x - width, y - width, x + width, y + width), "#d0d6dc")
    for r in (675, 760):
        draw.ellipse((768 - r, 2304 - r, 768 + r, 2304 + r), outline="#edf2f8", width=5)

    # Printed in mixer coordinates for alignment across separate recessed panels.
    def at(x, y):
        return 2304 + (x - 145) * 5.4, 2304 - (y + 10) * 5.4

    def label(x, y, legend, size=22, color=white):
        text(*at(x, y), legend, size, color)

    def line(x, y, u, v, width=3, color=white):
        draw.line([at(x, y), at(u, v)], color, width)

    for x, legend in [(95, "FILTER"), (192, "LOW EQ")]:
        label(x + 30, 106, legend, 22)
        for i in range(-10, 11):
            a = pi * i / 28 * 2
            r = 25 if i % 5 == 0 else 22
            line(
                x + 20 * sin(a),
                80 + 20 * cos(a),
                x + r * sin(a),
                80 + r * cos(a),
                4 if i % 5 else 7,
                orange if i == 0 else white,
            )
        label(x - 22, 58, "-")
        label(x + 22, 58, "+")
    for i in range(-10, 11):
        w = 8 if i % 5 == 0 else 4
        for sign in (-1, 1):
            line(65 + sign * 6, -5 + 3.4 * i, 65 + sign * (6 + w), -5 + 3.4 * i, 4)
            line(145 + 3.6 * i, -118 + sign * 6, 145 + 3.6 * i, -118 + sign * (6 + w), 4)
        if i % 5 == 0:
            label(45, -5 + 3.4 * i, f"{i / 2 + 5:g}", 19)
    for i in range(4):
        label(148 + (i % 2) * 58, 45 - (i // 2) * 56, "0" + str(i + 1), 20)
    label(65, 40, "LEVEL", 23)
    label(145, -89, "CROSS FADER", 21)
    label(93, -118, "A", 30, ice)
    label(197, -118, "B", 30, orange)
    line(27, -78, 263, -78, 2, "#8a97a6")
    label(49, 105, "MX   /   02", 30)
    label(49, 97, "STEREO", 17, ice)
    label(245, -117, "OUTPUT", 18)
    for col in (-1, 1):
        for i in range(18):
            c = "#27343f" if i > (13 if col == 1 else 11) else orange if i >= 10 else ice
            line(247 + col * 4, -54 + i * 5.2, 253 + col * 4, -54 + i * 5.2, 14, c)
    label(246, 45, "L   R", 17)
    # Deck legends use the same transform as the vinyl plinth.
    text(2810, 195, "D / 45", 56)
    text(2810, 244, "DIRECT  CONTROL", 18, ice)
    text(1724, 1167, "START   /   STOP", 17)
    text(2790, 1342, "33     45", 20)
    atlas.save(ASSETS / "textures/dj_turntable.png")


def materials(stage):
    for key, (color, metal, rough) in FINISH.items():
        # Author black emission on each key so the Viewer can update it in-place.
        path = ROOT + "/Looks/" + key
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        t = Sdf.ValueTypeNames
        rgb = shader.CreateInput("diffuseColor", t.Color3f)
        rgb.Set(Gf.Vec3f(*color))
        shader.CreateInput("metallic", t.Float).Set(metal)
        shader.CreateInput("roughness", t.Float).Set(rough)
        if key.startswith("pad_"):
            shader.CreateInput("emissiveColor", t.Color3f).Set(Gf.Vec3f(0))
        if key.startswith("light_") or key in ("amber", "ice"):
            shader.CreateInput("emissiveColor", t.Color3f).Set(Gf.Vec3f(*color) * 0.38)
        if key in ("deck", "mixer", "vinyl", "strobe"):
            reader = UsdShade.Shader.Define(stage, path + "/UV")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", t.String).Set("st")
            tex = UsdShade.Shader.Define(stage, path + "/Print")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", t.Asset).Set(Sdf.AssetPath("../textures/dj_turntable.png"))
            tex.CreateInput("sourceColorSpace", t.Token).Set("sRGB")
            tex.CreateInput("st", t.Float2).ConnectToSource(reader.CreateOutput("result", t.Float2))
            rgb.ConnectToSource(tex.CreateOutput("rgb", t.Float3))
        mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", t.Token))


def solid(body, name, key, points, *, smooth=None):
    """A single outward-wound hull. Keep thin bevels in mm until PhysX cooking."""
    vertices = np.asarray(points)
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    normals = hull.equations[:, :3]
    a, b, c = vertices[faces].transpose(1, 0, 2)
    flip = np.sum(np.cross(b - a, c - a) * normals, axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    vertices = vertices[hull.vertices]
    faces = np.searchsorted(hull.vertices, faces)
    stage = body.GetStage()
    mesh = UsdGeom.Mesh.Define(stage, body.GetPath().AppendChild(name))
    mesh.AddScaleOp().Set(Gf.Vec3f(0.001))
    mesh.CreatePointsAttr(vertices.astype("f"))
    mesh.CreateFaceVertexIndicesAttr(faces.ravel().astype("i"))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([FINISH[key][0]])
    material = UsdShade.Material.Get(stage, ROOT + "/Looks/" + key)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if smooth is not None:
        origin, flat = smooth
        xy = vertices[faces.ravel(), :2] - origin
        xy -= np.clip(xy, -np.array(flat), flat)
        n = normals.repeat(3, axis=0)
        xy /= np.maximum(1e-8, np.linalg.norm(xy, axis=1, keepdims=True))
        s = np.linalg.norm(n[:, :2], axis=1)
        mask = (xy * n[:, :2]).sum(1) > 0.94 * s
        n[mask, :2] = xy[mask] * s[mask, None]
        mesh.CreateNormalsAttr(n.astype("f"))
        mesh.SetNormalsInterpolation("faceVarying")
    if key in ("vinyl", "strobe", "deck", "mixer"):
        x, y = vertices[:, :2].T
        if key in ("vinyl", "strobe"):
            scale = 750 / (118 if key == "vinyl" else 128)
            u, v = 768 + x * scale, (2304 if key == "vinyl" else 768) + y * scale
        elif key == "deck":
            u, v = 2304 + (x + 215) * 4.8, 2304 + y * 4.8
        else:
            u, v = 2304 + (x - 145) * 5.4, 768 + (y + 10) * 5.4
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
        )
        st.Set((np.column_stack((u, v)) / 3072).astype("f"))


def disc(body, name, key, x, y, z, top, radius, taper=0, n=32):
    a = np.arange(n) * (2 * pi / n)
    points = [
        (x + r * cos(t), y + r * sin(t), h)
        for h, r in [(z, radius), (top, radius - taper)]
        for t in a
    ]
    solid(body, name, key, points, smooth=((x, y), (0, 0)))


def panel(body, name, key, x, y, z, w, d, height, r=0, bevel=0):
    profile = [(z, bevel), (z + height, bevel)]
    if bevel:
        profile[1:1] = [(z + bevel, 0), (z + height - bevel, 0)]
    angles = np.linspace(0, pi / 2, 5) if r else [0]
    points = [
        (x + i * (w / 2 - r + (r - b) * cos(a)), y + j * (d / 2 - r + (r - b) * sin(a)), h)
        for h, b in profile
        for i, j in product((-1, 1), repeat=2)
        for a in angles
    ]
    solid(body, name, key, points, smooth=((x, y), (w / 2 - r, d / 2 - r)) if r else None)


def rod(body, name, key, start, end, radius):
    shaft = np.subtract(end, start)
    axis = np.cross(shaft, [0, 0, 1])
    axis = radius * axis / np.linalg.norm(axis)
    up = np.cross(axis, shaft) / np.linalg.norm(shaft)
    solid(
        body,
        name,
        key,
        [p + axis * cos(a) + up * sin(a) for p in (start, end) for a in np.arange(16) * pi / 8],
    )


def housing(base):
    for name, x, y, w, d in [("deck", -215, 0, 310, 285), ("mixer", 145, -10, 270, 275)]:
        for i, (a, b) in enumerate(product((-1, 1), repeat=2)):
            disc(
                base,
                f"{name}_foot{i}",
                "rubber",
                x + a * (w / 2 - 25),
                y + b * (d / 2 - 25),
                0,
                6,
                15,
            )
        panel(base, name + "_lower", "rubber", x, y, 6, w - 8, d - 8, 6, 12, 1.5)
        panel(base, name + "_case", "graphite", x, y, 12, w, d, 26, 12, 2)
        panel(base, name + "_trim", "alloy", x, y, 38, w - 3, d - 3, 1.5, 10, 0.4)
        panel(base, name + "_seal", "rubber", x, y, 39.5, w - 4, d - 4, 3, 10, 0.6)
        for i, (a, b) in enumerate(product((-1, 1), repeat=2)):
            sx, sy = x + a * (w / 2 - 12), y + b * (d / 2 - 12)
            disc(base, f"{name}_bolt{i}", "alloy", sx, sy, 47.5, 48.3, 3.1, 0.6, n=16)
            disc(base, f"{name}_hex{i}", "rubber", sx, sy, 48.3, 48.6, 1.25, n=6)
    panel(base, "plinth", "deck", -215, 0, 42.5, 310, 285, 5, 11, 1.2)
    disc(base, "bearing", "rubber", -215, 0, 47.5, 51, 131, n=64)
    disc(base, "bearing_race", "alloy", -215, 0, 51, 53, 130, 1, n=64)
    disc(base, "hub", "acetal", -215, 0, 53, 54, 49)
    # Recessed mixer top with real voids under the two stems and all four keys.
    # Only the exposed perimeter corners are rounded.
    slots = [(62.5, 67.5, -46, 36), (102, 188, -120.5, -115.5)]
    slots.extend((x - 19, x + 19, y - 19, y + 19) for x, y in product((148, 206), (20, -36)))
    rectangles = [(10, 280, -147.5, 127.5)]
    for l, r, b, t in slots:
        pieces = []
        for x0, x1, y0, y1 in rectangles:
            if x0 >= r or x1 <= l or y0 >= t or y1 <= b:
                pieces.append((x0, x1, y0, y1))
                continue
            a, c = max(l, x0), min(r, x1)
            for shape in ((x0, a, y0, y1), (c, x1, y0, y1), (a, c, y0, b), (a, c, t, y1)):
                if shape[1] > shape[0] and shape[3] > shape[2]:
                    pieces.append(shape)
        rectangles = pieces
    for i, (x0, x1, y0, y1) in enumerate(rectangles):
        points = []
        for z, b in [(42.5, 0.8), (43.3, 0), (46.7, 0), (47.5, 0.8)]:
            for x, y in product((x0, x1), (y0, y1)):
                u = int(x == 280) - int(x == 10)
                v = int(y == 127.5) - int(y == -147.5)
                if u and v:
                    points.extend(
                        (x + u * ((11 - b) * cos(a) - 11), y + v * ((11 - b) * sin(a) - 11), z)
                        for a in np.linspace(0, pi / 2, 8)
                    )
                else:
                    points.append((x - u * b, y - v * b, z))
        solid(base, f"mixer_{i}", "mixer", points)
    for i, x in enumerate((95, 192)):
        disc(base, f"eq_seat{i}", "rubber", x, 80, 47.5, 49.5, 18)
        disc(base, f"eq_trim{i}", "alloy", x, 80, 49.5, 50.5, 17.5, 0.6)
    # A parked pickup over the outside groove. The work arc is on the opposite side.
    for name, key, z, top, radius in [
        ("pivot", "rubber", 47.5, 55, 20),
        ("trim", "alloy", 55, 59, 18),
        ("bearing", "acetal", 59, 74, 15),
        ("gimbal", "bright", 74, 79, 13),
        ("knob", "graphite", 79, 85, 10),
        ("bolt", "alloy", 85, 86, 4),
    ]:
        disc(base, "arm_" + name, key, -334, 105, z, top, radius)
    line = [(-334, 105, 77), (-329, 60, 77), (-313, 30, 77), (-307, 4, 77)]
    for i in range(3):
        rod(base, f"tube{i}", "bright", line[i], line[i + 1], 3.2)
    rod(base, "weight", "graphite", (-334, 110, 77), (-336, 129, 77), 9)
    rod(base, "weight_end", "alloy", (-336, 129, 77), (-336.3, 132, 77), 8)
    panel(base, "headshell", "acetal", -307, 0, 74, 14, 25, 6, 2, 0.8)
    panel(base, "cartridge", "amber", -307, -6, 70.8, 10, 10, 3.2, 1.5)
    rod(base, "lift", "alloy", (-311, -2, 78), (-322, 0, 83), 1.3)
    disc(base, "play_seat", "rubber", -334, -106, 47.5, 50, 16)
    disc(base, "play_ring", "ice", -334, -106, 50, 51.5, 14)
    disc(base, "play", "graphite", -334, -106, 51.5, 54.5, 12, 1)
    solid(
        base,
        "play_mark",
        "white",
        [(-334 + x, -106 + y, z) for z in (54.5, 55) for x, y in [(-3, -4), (-3, 4), (4, 0)]],
    )
    for i, x in enumerate((-119, -106)):
        disc(base, f"speed_{i}", "ice" if i == 0 else "acetal", x, -109, 47.5, 50, 4, 0.4)


def platter(body):
    # The label, cue tape and strobe rows all share the unpowered spindle.
    disc(body, "rotor", "graphite", 0, 0, -7.5, -4, 125, -3, n=64)
    disc(body, "rim", "bright", 0, 0, -4, 1, 128, n=64)
    disc(body, "dots", "strobe", 0, 0, 1, 4, 128, 1, n=64)
    disc(body, "slipmat", "rubber", 0, 0, 4, 6, 119, n=64)
    disc(body, "surface", "vinyl", 0, 0, 6, 8, 118, n=64)
    disc(body, "spindle", "bright", 0, 0, 8, 14, 3.7, 0.5)


def fader(body, cross):
    def cap(name, key, z, w, d, h, r, bevel=0):
        if cross:
            w, d = d, w
        panel(body, name, key, 0, 0, z, w, d, h, r, bevel)

    cap("stem", "alloy", -5, 3.4, 6, 9, 0.6)
    cap("cap", "acetal", 4, 24, 14, 11, 2, 1)
    cap("brushed", "alloy", 15, 22, 12, 2.5, 1.5, 0.45)
    cap("pointer", "amber" if cross else "ice", 17.5, 21, 1.6, 0.6, 0.5)


def eq(body, key):
    disc(body, "skirt", "alloy", 0, 0, 3, 6, 15.5, 1)
    disc(body, "barrel", "rubber", 0, 0, 6, 25, 13.7)
    for i, a in enumerate(np.arange(28) * pi / 14):
        disc(body, f"knurl{i}", "acetal", 13.6 * cos(a), 13.6 * sin(a), 6, 25, 1, 0.1, 10)
    disc(body, "bevel", "alloy", 0, 0, 25, 26, 13.5, 1)
    disc(body, "face", "graphite", 0, 0, 26, 26.6, 12)
    panel(body, "pointer", key, 0, 6.7, 26.6, 1.8, 10.5, 0.7, 0.5)


def pad(body, i):
    panel(body, "guide", "rubber", 0, 0, -6.4, 34, 34, 1.6, 4.5, 0.5)
    panel(body, "diffuser", f"light_{i}", 0, 0, -4.8, 35, 35, 2.6, 4.5, 0.7)
    panel(body, "cap", f"pad_{i}", 0, 0, -2.2, 33.2, 33.2, 2.2, 4, 0.85)


def mass_properties(body, mass):
    # Integrate the actual closed solids. Equal bulk density for the hollow
    # assemblies, material densities for the moulded fader, stem and insert.
    parts = []
    for mesh in body.GetChildren():
        v = np.array(mesh.GetAttribute("points").Get(), float) * 0.001
        faces = np.array(mesh.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
        density = (
            1
            if mass
            else {"cap": 1410, "stem": 2700, "brushed": 2700, "pointer": 1180}[mesh.GetName()]
        )
        parts.append(trimesh.triangles.mass_properties(v[faces], density=density))
    total = sum(p.mass for p in parts)
    center = sum(p.mass * p.center_mass for p in parts) / total
    inertia = np.zeros((3, 3))
    for p in parts:
        d = p.center_mass - center
        inertia += p.inertia + p.mass * ((d @ d) * np.eye(3) - np.outer(d, d))
    values, axes = np.linalg.eigh(inertia * ((mass or total) / total))
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    quat = np.roll(Rotation.from_matrix(axes).as_quat(), 1)
    return float(mass or total), Gf.Vec3f(*center), Gf.Vec3f(*values), Gf.Quatf(*quat)


def mechanism(stage, body, mass, axis, limits, damping, spring=0):
    prim = stage.OverridePrim(body.GetPath())
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(False)
    physx(prim, "RigidBody", "disableGravity", False)
    physx(prim, "RigidBody", "sleepThreshold", 0.0)
    physx(prim, "ContactReport", "threshold", 0.0)
    mass, center, moments, axes = mass_properties(body, mass)
    api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(center)
    api.CreateDiagonalInertiaAttr(moments)
    api.CreatePrincipalAxesAttr(axes)
    if not axis:
        # The rack is bolted to the worktop. Its bearings support the platter
        # and rotary controls, and the fader guides carry their vertical load.
        joint = UsdPhysics.FixedJoint.Define(stage, ROOT + "/mount")
        joint.CreateBody1Rel().SetTargets([body.GetPath()])
        joint.CreateLocalPos0Attr(Gf.Vec3f(mm(ORIGIN)))
        return
    rotary = axis == "spin"
    kind = UsdPhysics.RevoluteJoint if rotary else UsdPhysics.PrismaticJoint
    joint = kind.Define(stage, str(body.GetPath()) + "_joint")
    joint.CreateBody0Rel().SetTargets([ROOT + "/base"])
    joint.CreateBody1Rel().SetTargets([body.GetPath()])
    joint.CreateAxisAttr("Z" if rotary else axis)
    joint.CreateLocalPos0Attr(Gf.Vec3f(body.GetAttribute("xformOp:translate").Get()))
    if limits:
        joint.CreateLowerLimitAttr(limits[0])
        joint.CreateUpperLimitAttr(limits[1])
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular" if rotary else "linear")
    drive.CreateTypeAttr("force")
    # USD rotary drives use degrees. The spindle has viscous drag only.
    drive.CreateDampingAttr(damping * pi / 180 if rotary else damping)
    drive.CreateStiffnessAttr(spring)
    drive.CreateTargetPositionAttr(0)
    drive.CreateTargetVelocityAttr(0)
    drive.CreateMaxForceAttr(10)


def build():
    model, sim = layer(), layer()
    model.SetDefaultPrim(UsdGeom.Xform.Define(model, ROOT).GetPrim())
    materials(model)
    physx(sim.DefinePrim("/Table"), "ContactReport", "threshold", 0.0)
    base = xform(sim, ROOT, ORIGIN)
    sim.SetDefaultPrim(base)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    physx(base, "Articulation", "enabledSelfCollisions", True)
    physx(base, "Articulation", "solverPositionIterationCount", 16)
    physx(base, "Articulation", "solverVelocityIterationCount", 2)
    for key, static, dynamic in [("Grip", 0.95, 0.85), ("Metal", 0.32, 0.27)]:
        mat = UsdShade.Material.Define(sim, ROOT + "/Physics/" + key)
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(dynamic)
        api.CreateRestitutionAttr(0.0)

    rack = xform(model, ROOT + "/base", (0, 0, 0))
    housing(rack)
    mechanism(sim, rack, 4, None, None, 0)
    vinyl = xform(model, ROOT + "/vinyl", (-215, 0, 61.5))
    platter(vinyl)
    mechanism(sim, vinyl, 0.35, "spin", None, 0.011)
    for name, x, y, axis, travel, damping in [
        ("ch_fader", 65, -5, "Y", 0.034, 0.55),
        ("xfader", 145, -118, "X", 0.036, 0.4),
    ]:
        body = xform(model, ROOT + "/" + name, (x, y, 47.5))
        fader(body, axis == "X")
        mechanism(sim, body, None, axis, (-travel, travel), damping)
    for name, x, key in [("eq_filter", 95, "ice"), ("eq_bass", 192, "amber")]:
        body = xform(model, ROOT + "/" + name, (x, 80, 47.5))
        eq(body, key)
        mechanism(sim, body, 0.021, "spin", (-126, 126), 0.02)
    for i in range(4):
        body = xform(model, ROOT + f"/pad_{i}", (148 + 58 * (i % 2), 20 - 56 * (i // 2), 54))
        pad(body, i)
        # 8 g silicone key. Gravity compresses a 140 N/m return spring by
        # 0.56 mm at rest, well above the 2 mm trigger in its 4.5 mm travel.
        mechanism(sim, body, 0.008, "Z", (-0.0045, 0), 0.8, 140)
    for mesh in model.Traverse():
        if not mesh.IsA(UsdGeom.Mesh):
            continue
        p = sim.OverridePrim(mesh.GetPath())
        UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
        physx(p, "Collision", "contactOffset", 0.00025)
        physx(p, "Collision", "restOffset", 0.0)
        physx(p, "ConvexHullCollision", "hullVertexLimit", 128)
        physx(p, "ConvexHullCollision", "minThickness", 0.00025)
        name = mesh.GetParent().GetName()
        key = "Grip" if name.startswith("pad_") or mesh.GetName() == "surface" else "Metal"
        material = UsdShade.Material.Get(sim, ROOT + "/Physics/" + key)
        UsdShade.MaterialBindingAPI.Apply(p).Bind(material, materialPurpose="physics")
    # Both stages resolve the same vertices, transforms and closed triangles.
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    out.GetPrimAtPath(ROOT).referenceList.prependedItems = [Sdf.Reference("./dj_console.usdc")]
    out.GetPrimAtPath("/Table").referenceList.explicitItems = [
        Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
    ]
    for layer_data, file in [(model.GetRootLayer(), "dj_console"), (out, "dj_turntable_physics")]:
        path = ASSETS / "models" / (file + ".usdc")
        existing = Sdf.Layer.FindOrOpen(str(path)) if path.exists() else None
        if existing and existing.ExportToString() == layer_data.ExportToString():
            continue
        if not layer_data.Export(str(path)):
            raise OSError(f"Cannot write {path}")


if __name__ == "__main__":
    artwork()
    build()
