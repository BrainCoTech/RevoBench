"""Build the posted rollerball, divided pen stand and three loose writing tools.

All dimensions are millimetres. The cap at -X goes into the turquoise well
(-X, -Y relative to the stand). The writing point faces +X at reset.
"""

from math import cos, pi, sin, tan

import numpy as np
import trimesh
from build_open_stapler import finish, shape
from build_common import MODELS, layer, physx, xform
from build_proposal_27_reindex_tubes import hull
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

DESK = 822.5
STAND = np.array([230, 500, DESK + 0.10])
FLOOR, RIM = 8, 86
WELL, WALL = 32, 2.2
PITCH = WELL + WALL
RADIUS = 7.4
SHAFT = np.array([0, -0.2, 8])
# Stay below the cooker's 64-vertex limit, even for a long tapered frustum.
# The posted cap and the sleeve have flats at exactly the same height.
SIDES = 28
SUPPORT = RADIUS * cos(pi / SIDES)
PEN = (178.1373, 360.7895, DESK + 0.10 + SUPPORT - SHAFT[2])

# Linear RGB, metallic, roughness, static/dynamic friction and effective
# density (kg/m³). Tubular parts include the refill and air in their section.
FINISH = {
    "lacquer": ((0.006, 0.135, 0.145), 0.28, 0.23, 0.35, 0.28, 925),
    "grip": ((0.010, 0.205, 0.195), 0.00, 0.64, 0.90, 0.80, 1080),
    "flute": ((0.005, 0.090, 0.095), 0.00, 0.68, 0.90, 0.80, 1080),
    "ebony": ((0.009, 0.016, 0.023), 0.09, 0.31, 0.35, 0.28, 1050),
    "gold": ((0.84, 0.52, 0.21), 0.88, 0.24, 0.35, 0.28, 1650),
    "clip": ((0.84, 0.52, 0.21), 0.94, 0.19, 0.35, 0.28, 7800),
    "steel": ((0.56, 0.62, 0.69), 0.91, 0.25, 0.35, 0.28, 2650),
    "sole": ((0.018, 0.022, 0.027), 0.00, 0.81, 0.85, 0.75, 1100),
    "brass": ((0.68, 0.39, 0.14), 0.86, 0.31, 0.40, 0.32, 8450),
    "slate": ((0.056, 0.071, 0.095), 0.68, 0.41, 0.40, 0.32, 2700),
    "rim": ((0.122, 0.152, 0.182), 0.72, 0.34, 0.40, 0.32, 2700),
    "turquoise": ((0.008, 0.44, 0.40), 0.36, 0.30, 0.40, 0.32, 2700),
    "ochre": ((0.98, 0.46, 0.028), 0.02, 0.35, 0.45, 0.34, 730),
    "claret": ((0.48, 0.048, 0.032), 0.02, 0.35, 0.45, 0.34, 730),
    "cedar": ((0.76, 0.48, 0.27), 0.00, 0.67, 0.53, 0.41, 550),
    "lead": ((0.042, 0.042, 0.046), 0.37, 0.42, 0.35, 0.28, 1800),
    "eraser": ((0.82, 0.25, 0.20), 0.00, 0.76, 0.80, 0.68, 1190),
    "ivory": ((0.86, 0.79, 0.62), 0.00, 0.42, 0.40, 0.32, 875),
    "indigo": ((0.024, 0.049, 0.24), 0.08, 0.30, 0.35, 0.28, 830),
}
FINISH["imprint"] = FINISH["lacquer"]
FINISH["tread"] = FINISH["grip"]


def artwork():
    """Flush foil lettering and a fine diamond pattern on the grip."""
    atlas = Image.new("RGB", (1024, 512), (18, 103, 106))
    draw = ImageDraw.Draw(atlas)
    foil = (247, 211, 154)
    draw.text((217, 256), "ROLLER", foil, ImageFont.load_default(32), anchor="mm")
    draw.rounded_rectangle((295, 234, 366, 278), 9, outline=foil, width=3)
    draw.text((330, 256), "0.5", foil, ImageFont.load_default(31), anchor="mm")
    y, x = np.indices((512, 512)) * (2 * pi / 512)
    lines = np.maximum(np.cos(24 * x + 32 * y), np.cos(24 * x - 32 * y))
    tint = 2 - 16 * np.clip((lines - 0.75) * 4, 0, 1)
    rubber = (tint[:, :, None] + [25, 126, 122]).astype("uint8")
    atlas.paste(Image.fromarray(rubber), (512, 0))
    atlas.save(MODELS.parent / "textures/insert_pen.png")


def print_surface(view, paint):
    path = str(paint.GetPath())
    t = Sdf.ValueTypeNames
    reader = UsdShade.Shader.Define(view, path + "/ST")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", t.String).Set("st")
    tex = UsdShade.Shader.Define(view, path + "/Print")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", t.Asset).Set(Sdf.AssetPath("../textures/insert_pen.png"))
    tex.CreateInput("sourceColorSpace", t.Token).Set("sRGB")
    tex.CreateInput("wrapT", t.Token).Set("repeat")
    tex.CreateInput("st", t.Float2).ConnectToSource(reader.CreateOutput("result", t.Float2))
    shader = UsdShade.Shader.Get(view, path + "/Surface")
    shader.GetInput("diffuseColor").ConnectToSource(tex.CreateOutput("rgb", t.Float3))


def unwrap(mesh, solid, tile):
    x, y, z = (solid.triangles.reshape(-1, 3) * 1000 - SHAFT).T
    u = (x - x.min()) / np.ptp(x)
    # Split the seam on the underside along a ring vertex.
    v = (np.arctan2(z, y) / (2 * pi) + 0.125).reshape(-1, 3) % 1
    v[(np.ptp(v, axis=1) > 0.5)[:, None] & (v < 0.5)] += 1
    st = np.column_stack((0.5 * tile + 0.01 + 0.48 * u, 1 - v.ravel()))
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    uv.Set(Vt.Vec2fArray.FromNumpy(st.astype("f")))


def turned(profile, axis, sides=SIDES):
    """Two exact section rings per convex frustum, including both end faces."""
    angles = (np.arange(sides) * 2 + 1) * pi / sides
    ring = np.column_stack([np.cos(angles), np.sin(angles)])

    def section(t, r):
        points = np.column_stack([r * ring, np.full(sides, t)])
        return points[:, [2, 0, 1]] + SHAFT if axis == 0 else points

    for name, material, t0, t1, r0, r1 in profile:
        yield name, material, np.vstack([section(t0, r0), section(t1, r1)]), axis


def rollerball():
    yield from turned(
        [
            ("crown", "ebony", -73, -71.5, 5.55, 7.05),
            ("crown_bezel", "gold", -71.5, -70.2, 7.05, 7.4),
            ("cap", "lacquer", -70.2, -34, 7.4, 7.4),
            ("cap_pinstripe", "gold", -34, -33.35, 7.4, 7.4),
            ("cap_lip", "lacquer", -33.35, -31.7, 7.4, 7.4),
            ("cap_band", "gold", -31.7, -29.3, 7.4, 7.25),
            ("cap_seam", "ebony", -29.3, -28, 6.55, 6.55),
            ("barrel", "imprint", -28, 9, 6.55, 6.85),
            ("collar", "gold", 9, 10.2, 6.85, 6.85),
            ("gasket", "ebony", 10.2, 11, 6.85, 6.85),
            ("grip_shoulder", "grip", 11, 13, 6.85, 7.4),
            ("grip_sleeve", "tread", 13, 47, 7.4, 7.4),
        ],
        0,
    )
    for i in range(3):
        x = 47 + 2 * i
        yield from turned(
            [
                (f"groove_{i}", "flute", x, x + 0.65, 7.12, 7.12),
                (f"rib_{i}", "grip", x + 0.65, x + 2, 7.4, 7.4),
            ],
            0,
        )
    yield from turned(
        [
            ("grip_lip", "grip", 53, 55, 7.4, 6.65),
            ("nose_band", "gold", 55, 56.5, 6.65, 6.65),
            ("nose", "steel", 56.5, 65.5, 6.65, 3.1),
            ("nose_seal", "ebony", 65.5, 66.3, 3.1, 2.8),
            ("ferrule", "steel", 66.3, 70, 2.8, 1.2),
            ("nib", "steel", 70, 72.5, 0.85, 0.48),
            ("ball", "lead", 72.5, 73, 0.48, 0.22),
        ],
        0,
    )

    # Bent spring clip. Its root and foot meet the upper cap facet. The
    # space under the blade stays open in both the display and the solver.
    def clip_section(x, half, low, high):
        return (
            np.array(
                [
                    (x, sign * y, z)
                    for sign in (-1, 1)
                    for y, z in [(half, low), (half, high - 0.18), (half - 0.22, high)]
                ]
            )
            + SHAFT
        )

    for name, a, b in (
        ("root", (-68, 1.68, SUPPORT, 9), (-65, 1.68, SUPPORT, 9.55)),
        ("blade", (-65, 1.68, 8.75, 9.55), (-40, 1.18, 8.14, 8.94)),
        ("foot", (-40, 1.18, 8.14, 8.94), (-38, 1.12, SUPPORT, 8.65)),
        ("curl", (-38, 1.12, SUPPORT, 8.65), (-36.4, 0.66, 7.9, 8.53)),
    ):
        points = np.vstack([clip_section(*a), clip_section(*b)])
        yield "clip_" + name, "clip", points, None


def pencils(eraser):
    # The yellow pencil points down. The shorter red one shows its freshly
    # sharpened cedar and graphite above the opposite side of the stand.
    colour = "ochre" if eraser else "claret"
    yield from turned([("hexagon", colour, 17, 152 if eraser else 137, 4.2, 4.2)], 2, 6)
    if eraser:
        yield from turned(
            [
                ("lead", "lead", 0, 3.5, 0.25, 1),
                ("wood", "cedar", 3.5, 17, 1, 3.85),
                ("ferrule", "steel", 152, 154, 4.15, 4.15),
                ("crimp", "lead", 154, 154.7, 4, 4),
                ("band", "steel", 154.7, 159, 4.15, 4.15),
                ("crimp_top", "lead", 159, 159.7, 4, 4),
                ("top", "steel", 159.7, 161, 4.15, 4.15),
                ("eraser", "eraser", 161, 169, 3.7, 3.7),
                ("roundover", "eraser", 169, 170, 3.7, 3.0),
            ],
            2,
            24,
        )
    else:
        yield from turned(
            [
                ("butt", "ebony", 0, 14, 3.85, 3.85),
                ("stripe", "gold", 14, 17, 3.85, 3.85),
                ("wood", "cedar", 137, 150.5, 3.85, 1),
                ("lead", "lead", 150.5, 154, 1, 0.20),
            ],
            2,
            24,
        )


def liner():
    yield from turned(
        [
            ("plug", "indigo", 0, 3, 4.6, 5.2),
            ("barrel", "ivory", 3, 96, 5.2, 5.2),
            ("band", "indigo", 96, 100, 5.2, 5.2),
            ("ring", "ivory", 100, 102, 5.2, 5.2),
            ("lip", "steel", 102, 104, 5.8, 5.8),
            ("cap", "indigo", 104, 136, 5.8, 5.35),
            ("bevel", "indigo", 136, 138, 5.35, 4.6),
            ("button", "ivory", 138, 139, 3.8, 3.8),
        ],
        2,
        24,
    )


def plinth(half, low, high, radius, bevel):
    points = []
    for z, inset in [(low, bevel), (low + bevel, 0), (high - bevel, 0), (high, bevel)]:
        for sx in (-1, 1):
            for sy in (-1, 1):
                for t in np.linspace(0, pi / 2, 3):
                    x = half - radius + (radius - inset) * cos(t)
                    y = half - radius + (radius - inset) * sin(t)
                    points.append((sx * x, sy * y, z))
    return points


def stand():
    yield "pad", "sole", plinth(36.3, 0, 1.4, 4, 0.25), None
    yield "reveal", "brass", plinth(37.5, 1.4, 2.6, 5, 0.25), None
    yield "base", "slate", plinth(37.5, 2.6, FLOOR, 5, 0.9), None
    half = WELL + WALL / 2

    # End panels contain the rounded outside corners. The two short legs
    # of the cross butt against the long divider, with no intersecting solids.
    def panel(start, end, corners=False):
        if not corners:
            return [(x, y) for x in (start, end) for y in (-WALL / 2, WALL / 2)]
        return [
            (x + sign * WALL * cos(t), WALL / 2 - WALL * sin(t))
            for sign, x in [(-1, start), (1, end)]
            for t in np.linspace(0, pi / 2, 7)
        ]

    def slab(points, offset, swap, low, high):
        return np.array(
            [
                (offset + y, x, z) if swap else (x, offset + y, z)
                for x, y in points
                for z in (low, high)
            ]
        )

    for name, offset, section, swap, mark in (
        ("front", -PITCH, panel(-half, half, True), False, True),
        ("back", PITCH, panel(-half, half, True), False, False),
        ("left", -PITCH, panel(-half, half), True, True),
        ("right", PITCH, panel(-half, half), True, False),
        ("divider", 0, panel(-half, half), False, True),
        ("divider_front", 0, panel(-half, -WALL / 2), True, True),
        ("divider_back", 0, panel(WALL / 2, half), True, False),
    ):
        if name == "back":
            section = [(x, -y) for x, y in section]
        yield name, "slate", slab(section, offset, swap, FLOOR, RIM - 4), None
        # The enamel changes at the slot boundary, without adding thickness.
        if mark and name != "divider_front":
            cut = [(0, -WALL / 2), (0, WALL / 2)]
            target = [p for p in section if p[0] < 0] + cut
            section = [p for p in section if p[0] > 0] + cut
            yield (
                name + "_mark",
                "turquoise",
                slab(target, offset, swap, RIM - 4, RIM),
                None,
            )
        tint = "turquoise" if name == "divider_front" else "rim"
        yield name + "_rim", tint, slab(section, offset, swap, RIM - 4, RIM), None


def neighbor(slot, yaw, tilt, foot, support):
    """Lean outwards with the bottom and rim each just clear at reset."""
    angle = np.deg2rad(tilt)
    orientation = Rotation.from_euler("ZY", [yaw, tilt], degrees=True)
    z = foot * sin(angle) + 0.05
    edge = (RIM - FLOOR - z) * tan(angle) + support / cos(angle)
    shift = Rotation.from_euler("z", yaw, degrees=True).apply([WELL / 2 - edge - 0.04, 0, 0])
    point = STAND + [slot[0] * PITCH / 2, slot[1] * PITCH / 2, FLOOR + z] + shift
    return point, orientation


def mass_properties(body, parts):
    """Integrate each solid, then shift its tensor to the common mass centre."""
    total = sum(p.mass for p in parts)
    center = sum(p.mass * p.center_mass for p in parts) / total
    tensor = np.zeros((3, 3))
    for p in parts:
        d = p.center_mass - center
        tensor += p.inertia + p.mass * ((d @ d) * np.eye(3) - np.outer(d, d))
    values, axes = np.linalg.eigh(tensor)
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    q = Rotation.from_matrix(axes).as_quat()
    api = UsdPhysics.MassAPI.Apply(body)
    api.CreateMassAttr(float(total))
    api.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
    api.CreatePrincipalAxesAttr(Gf.Quatf(q[3], *q[:3]))


def normals(mesh, solid, axis):
    # Smooth just the sides of turned parts, keeping all cut ends sharp.
    n = solid.face_normals
    values = np.repeat(n[:, None, :], 3, axis=1)
    radial = solid.triangles.copy()
    if axis == 0:
        radial -= SHAFT * 0.001
    radial[:, :, axis] = 0
    scale = np.sqrt(np.maximum(0, 1 - n[:, axis] ** 2))
    radial *= (scale[:, None] / np.linalg.norm(radial, axis=2))[:, :, None]
    radial[:, :, axis] = n[:, axis, None]
    sides = scale > 1e-5
    values[sides] = radial[sides]
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(values.reshape(-1, 3).astype("f")))
    mesh.SetNormalsInterpolation("faceVarying")


def build_body(view, sim, name, pose, pieces, materials):
    xyz, rotation = pose
    q = rotation.as_quat()
    display = xform(view, "/World/Objects/" + name, xyz)
    rigid = xform(sim, "/" + name, xyz)
    for p in (display, rigid):
        UsdGeom.Xformable(p).AddOrientOp().Set(Gf.Quatf(q[3], *q[:3]))
    model = UsdGeom.Xform.Define(view, display.GetPath().AppendChild("Model")).GetPrim()
    body = UsdPhysics.RigidBodyAPI.Apply(rigid)
    body.CreateRigidBodyEnabledAttr(True)
    body.CreateKinematicEnabledAttr(False)
    physx(rigid, "RigidBody", "sleepThreshold", 0.0)
    physx(rigid, "ContactReport", "threshold", 0.0)
    rigid.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False).Set(
        False
    )

    parts = []
    for key, material, points, axis in pieces:
        points = np.round(points, 7)
        solid = trimesh.Trimesh(points * 0.001, hull(points), process=False)
        solid.remove_unreferenced_vertices()
        solid.density = FINISH[material][-1]
        parts.append(solid.mass_properties)
        # Both meshes share indexed triangles and the same mm-to-m scale.
        paint, surface = materials[material]
        visual = shape(model, key, solid)
        visual.CreateDisplayColorAttr([FINISH[material][0]])
        if axis is not None and key != "hexagon":
            normals(visual, solid, axis)
        if material in ("imprint", "tread"):
            unwrap(visual, solid, int(material == "tread"))
        UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(paint)
        p = shape(rigid, key, solid).GetPrim()
        UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
        physx(p, "Collision", "contactOffset", 0.00025)
        physx(p, "Collision", "restOffset", 0.0)
        physx(p, "ConvexHullCollision", "minThickness", 0.0)
        p.CreateAttribute(
            "physxConvexHullCollision:hullVertexLimit",
            Sdf.ValueTypeNames.Int,
            custom=False,
        ).Set(64)
        UsdShade.MaterialBindingAPI.Apply(p).Bind(surface, materialPurpose="physics")
    mass_properties(rigid, parts)


def main():
    artwork()
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    materials = {}
    for name, spec in FINISH.items():
        paint, surface = finish(view, sim, name, spec[:-1])
        if name in ("imprint", "tread"):
            print_surface(view, paint)
        UsdPhysics.MaterialAPI(surface.GetPrim()).CreateDensityAttr(spec[-1])
        materials[name] = paint, surface
    flat = Rotation.identity()
    for name, pose, parts in (
        ("holder", (STAND, flat), stand()),
        ("pen", (PEN, flat), rollerball()),
        (
            "neighbor_pen_0",
            neighbor((1, -1), 0, 12, 0.25 * cos(pi / 24), 4.2 * cos(pi / 6)),
            pencils(True),
        ),
        (
            "neighbor_pen_1",
            neighbor((-1, 1), 180, 11, 3.85 * cos(pi / 24), 4.2 * cos(pi / 6)),
            pencils(False),
        ),
        (
            "neighbor_pen_2",
            neighbor((1, 1), 90, 10, 4.6 * cos(pi / 24), 5.2 * cos(pi / 24)),
            liner(),
        ),
    ):
        build_body(view, sim, name, pose, parts, materials)
    view.GetRootLayer().Export(str(MODELS / "insert_pen.usdc"))

    table = sim.DefinePrim("/Table")
    table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
    physx(table, "ContactReport", "threshold", 0.0)
    for p in table.GetChildren():
        if p.HasAPI(UsdPhysics.CollisionAPI):
            physx(p, "Collision", "contactOffset", 0.00025)
            physx(p, "Collision", "restOffset", 0.0)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    out.GetPrimAtPath("/Table").referenceList.explicitItems = [
        Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
    ]
    out.Export(str(MODELS / "insert_pen_physics.usdc"))


if __name__ == "__main__":
    main()
