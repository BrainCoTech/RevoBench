"""Build the linen expanding folio and posted rollerball. Dimensions in mm."""

import numpy as np
import trimesh
from build_insert_pen import FINISH as PEN_FINISH
from build_insert_pen import (
    SUPPORT,
    build_body,
    mass_properties,
    print_surface,
    rollerball,
)
from build_open_stapler import finish, rod, shape
from build_common import MODELS, layer, mm, physx, xform
from build_proposal_27_reindex_tubes import hull
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

BODY, COVER = "E_body_1", "E_envelope_2"
ORIGIN = np.array([0, 479, 822.6])
PIVOT = np.array([0, 110, 59.0])
PEN = (290.2, 401 - 0.4 * np.cos(np.pi / 6), 822.6 + SUPPORT - 8)
# Linear RGB, metallic, roughness, friction (static / dynamic), kg per m³.
# The board densities include the bookcloth and glue. The paper block
# represents 80 gsm sheets at a 0.105 mm pitch.
FINISH = {
    "linen": ((0.026, 0.107, 0.13), 0, 0.83, 0.58, 0.46, 665),
    "binding": ((0.015, 0.055, 0.074), 0, 0.59, 0.58, 0.46, 710),
    "crease": ((0.006, 0.023, 0.032), 0, 0.73, 0.58, 0.46, 710),
    "saddle": ((0.37, 0.121, 0.043), 0, 0.51, 0.61, 0.51, 780),
    "gusset": ((0.28, 0.074, 0.022), 0, 0.68, 0.6, 0.5, 710),
    "vellum": ((0.85, 0.781, 0.65), 0, 0.82, 0.52, 0.41, 760),
    "sheet": ((0.94, 0.902, 0.789), 0, 0.86, 0.52, 0.41, 760),
    "tab": ((0.075, 0.31, 0.30), 0, 0.68, 0.52, 0.41, 710),
    "trim": ((0.76, 0.47, 0.19), 0.85, 0.26, 0.32, 0.25, 8400),
    "pin": ((0.37, 0.201, 0.085), 0.76, 0.35, 0.32, 0.25, 2700),
    "rivet": ((0.81, 0.56, 0.27), 0.9, 0.24, 0.32, 0.25, 8400),
}


# An atlas keeps the bookcloth, printed stationery and stitched pocket on
# the faces of their solids. No decals or visual-only geometry.
TILES = {
    "bookcloth": (0, 0, 2048, 1392),
    "label": (0, 1400, 800, 220),
    "document": (1256, 1400, 792, 590),
    "pocket": (0, 1630, 944, 400),
    "note": (952, 1630, 296, 400),
}


def artwork():
    atlas = Image.new("RGB", (2048, 2048))
    ink, foil, cream = (25, 57, 64), (227, 190, 127), (249, 244, 227)
    for name, (u, v, width, height) in TILES.items():
        tile = Image.new("RGB", (width, height), cream)
        draw = ImageDraw.Draw(tile)

        def text(x, y, label, size, color=ink, draw=draw):
            draw.text((x, y), label, font=ImageFont.load_default(size), fill=color, anchor="mm")

        if name == "bookcloth":
            # Crossed flax yarns with an alternating over/under weave.
            y, x = np.indices((128, 128))
            warp = np.cos(x * np.pi / 2)
            weft = np.cos(y * np.pi / 2)
            grain = (warp + weft) * 5 + 6 * np.cos((x + y) * np.pi / 4)
            grain += np.random.default_rng(74).normal(0, 3, x.shape)
            patch = Image.fromarray((grain[:, :, None] + [29, 79, 83]).astype("uint8"))
            for i in range(0, width, 128):
                for j in range(0, height, 128):
                    tile.paste(patch, (i, j))
            draw.rounded_rectangle((25, 25, 2023, 1367), 29, outline=(15, 57, 61), width=5)
            for x in range(55, 1995, 21):
                for y in (27, 1364):
                    draw.line((x, y, x + 12, y), fill=(118, 146, 131), width=3)
            for y in range(55, 1340, 21):
                for x in (27, 2020):
                    draw.line((x, y, x, y + 12), fill=(118, 146, 131), width=3)
            # Small foil-blocked sun rising behind the leaves of an open book.
            for i in (0, 13, 26, 39):
                draw.arc((942 + i, 515 + i, 1106 - i, 679 - i), 180, 360, fill=foil, width=5)
            for y in (602, 620, 638, 656):
                draw.line([(923, y), (970, y), (1024, y + 17), (1078, y), (1125, y)], foil, 5)
            for i, letter in enumerate("FOLIO"):
                text(892 + 66 * i, 758, letter, 75, foil)
            text(1024, 838, "F I E L D    N O T E S     /     0 4", 23, foil)
        elif name == "label":
            draw.rounded_rectangle((21, 19, 778, 200), 5, outline=ink, width=4)
            draw.line((187, 20, 187, 199), ink, 4)
            text(105, 112, "04", 84)
            text(482, 112, "F I E L D    N O T E S", 46)
        elif name in ("document", "note"):
            if name == "document":
                text(125, 53, "FIELD NOTES", 26)
                text(690, 53, "NO.  04", 20)
                draw.line((44, 82, 748, 82), ink, 3)
            else:
                text(148, 44, "MEMORANDUM", 20)
            for y in range(120 if name == "document" else 85, height - 48, 33):
                draw.line((34, y, width - 34, y), (176, 191, 180), 1)
        else:
            draw.rectangle((0, 0, width, height), (154, 73, 38))
            for i in range(17, width - 17, 13):
                draw.line((i, 381, i + 7, 381), (232, 181, 126), 2)
            draw.line((0, 392, width, 392), (105, 52, 32), 4)
        atlas.paste(tile, (u, v))
    atlas.save(MODELS.parent / "textures/folder_store_pen.png")


def printed(view, material):
    path = str(material.GetPath())
    t = Sdf.ValueTypeNames
    reader = UsdShade.Shader.Define(view, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", t.String).Set("st")
    tex = UsdShade.Shader.Define(view, path + "/Print")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", t.Asset).Set(Sdf.AssetPath("../textures/folder_store_pen.png"))
    tex.CreateInput("sourceColorSpace", t.Token).Set("sRGB")
    tex.CreateInput("st", t.Float2).ConnectToSource(reader.CreateOutput("result", t.Float2))
    shader = UsdShade.Shader.Get(view, path + "/Surface")
    shader.GetInput("diffuseColor").ConnectToSource(tex.CreateOutput("rgb", t.Float3))


def unwrap(mesh, solid, name):
    u, v, w, h = TILES[name]
    x, y, z = solid.vertices.T
    if name == "label":
        y = -z
    elif name == "note":
        y = -y
    elif name == "pocket":
        y = (y + 0.212) / (1 + x * 2.4)
    coords = np.column_stack((-x, y))
    st = (coords - coords.min(axis=0)) / np.ptp(coords, axis=0)
    st = (st * [w - 5, 5 - h] + [u + 2.5, 2048 - v - 2.5]) / 2048
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    uv.Set(Vt.Vec2fArray.FromNumpy(st.astype("f")))


def board(x0, x1, y0, y1, z0, z1, r=4, bevel=0.32):
    """Four rounded sections, 48 hull vertices including the edge bevels."""
    rings = []
    for z, inset in ((z0, bevel), (z0 + bevel, 0), (z1 - bevel, 0), (z1, bevel)):
        for i, (x, y) in enumerate(
            [(x1 - r, y1 - r), (x0 + r, y1 - r), (x0 + r, y0 + r), (x1 - r, y0 + r)]
        ):
            for t in np.linspace(i, i + 1, 3) * np.pi / 2:
                rings.append((x + (r - inset) * np.cos(t), y + (r - inset) * np.sin(t), z))
    return np.array(rings)


def press(x, z, y0, y1, radius):
    return rod((x, y0, z), (x, y1, z), radius, n=28)


def bottom():
    yield "back_board", "binding", board(-144, 144, -110, 111, 0, 3.6, 6, 0.55)
    # Wrapped backbone, exterior label holder and flush brass corner studs.
    yield "spine", "binding", board(-143, 143, 3.6, 56.5, 108.3, 111.7, 2, 0.45)[:, [0, 2, 1]]
    for i, z in enumerate((8, 51.8)):
        yield (
            f"rule_{i}",
            "trim",
            board(-138, 138, z, z + 0.85, 111.7, 112.2, 0.4, 0.1)[:, [0, 2, 1]],
        )
    yield "window", "trim", board(-56, 56, 14, 46, 111.7, 112.45, 2.5, 0.24)[:, [0, 2, 1]]
    yield "label", "vellum", board(-51, 51, 16, 44, 112.45, 112.85, 1, 0.09)[:, [0, 2, 1]]
    for side in (-1, 1):
        x = side * 108
        yield f"rim_{x + 108}", "pin", press(x, 30, 111.7, 112.65, 5.7)
        yield f"stud_{x + 108}", "rivet", press(x, 30, 112.65, 113.45, 4.2)
        yield f"head_{x + 108}", "trim", press(x, 30, 113.45, 113.85, 2.9)
        yield f"fastener_{x + 108}", "pin", press(side * 53.5, 30, 112.45, 113, 1.45)
    for i, (a, b) in enumerate(((-141, -118), (-70, 70), (118, 141))):
        yield f"hinge_{i}", "pin", rod((a, 110, 59), (b, 110, 59), 2.5)
    # Three folders with exposed offset tabs, loose-leaf edges and a top sheet.
    for i in range(3):
        z = 3.6 + i * 1.8
        edge = -96 + 0.8 * i
        yield (
            f"file_{i}",
            ("saddle", "tab", "binding")[i],
            board(-132, 132, edge, 103, z, z + 0.6, 3, 0.16),
        )
        x = -124 + 84 * i
        yield (
            f"index_{i}",
            ("saddle", "tab", "binding")[i],
            board(x, x + 63, -104, edge, z, z + 0.6, 3, 0.1),
        )
        yield f"paper_{i}", "vellum", board(-129, 129, edge + 3, 101, z + 0.6, z + 1.8, 2, 0.14)
    yield "document", "sheet", board(-127, 127, -89, 100, 9, 9.5, 1, 0.12)
    # Broad bellows across the fore edge. Leave the long sides clear
    # between the two corner folds for a fingertip to lift the board.
    for i in range(6):
        z = 3.6 + 8.8 * i
        dy = 4.2 if i % 2 == 0 else -4.2
        y = -110 if i % 2 == 0 else -105.8
        panel = board(-140, 140, z, z + 8.8, y, y + 1.35, 1, 0.12)[:, [0, 2, 1]]
        panel[:, 1] += (panel[:, 2] - z) * dy / 8.8
        yield f"pleat_{i}", "gusset" if i % 2 else "saddle", panel
        for side, key in ((-1, "left"), (1, "right")):
            fold = board(-104.45, -67, z, z + 8.8, 137.5, 138.85, 1.1, 0.14)[:, [2, 0, 1]]
            fold[:, 0] = side * (fold[:, 0] - (fold[:, 2] - z) * dy / 8.8 - (4.2 if i % 2 else 0))
            yield f"{key}_fold_{i}", "saddle" if i % 2 else "gusset", fold


def top():
    yield "bookcloth", "linen", board(-144, 144, -110, 86, 57.35, 60.65, 6, 0.55)
    yield "fold", "crease", board(-140, 140, 86, 89, 57.7, 59.8, 1.4, 0.33)
    yield "binding", "binding", board(-144, 144, 89, 107.5, 57.35, 60.65, 3, 0.48)
    yield "fillet", "trim", board(-139, 139, 93, 94, 60.65, 61.06, 0.45, 0.1)
    for i, x in enumerate((-94, 94)):
        yield f"knuckle_{i}", "trim", rod((x - 23.8, 110, 59), (x + 23.8, 110, 59), 2.5)
        yield f"leaf_{i}", "pin", board(x - 23.8, x + 23.8, 96.5, 107.5, 60.65, 61.35, 1.4, 0.15)
        for j, offset in enumerate((-16, 16)):
            yield f"rivet_{i}_{j}", "rivet", press(x + offset, 101.8, 61.35, 62, 1.65)[:, [0, 2, 1]]
    # Sloped interior slip pocket with two stepped card edges.
    yield "lining", "vellum", board(-137, 137, -104, 80, 56.7, 57.35, 5, 0.14)
    yield "card", "tab", board(-120, -24, -92, 45, 56.1, 56.7, 3, 0.12)
    yield "note", "sheet", board(-116, -28, -88, 37, 55.6, 56.1, 2, 0.11)
    pocket = board(-135, 135, -102, -5, 54.4, 55.6, 5, 0.24)
    pocket[:, 1] += (pocket[:, 1] + 102) * pocket[:, 0] * 0.0024
    yield "pocket", "saddle", pocket
    yield "pocket_hem", "gusset", board(-130, 130, -102, -94, 55.6, 56.7, 2, 0.18)
    for name, x, y in (("left", -135, -42), ("right", 128, 18)):
        yield name + "_hem", "gusset", board(x, x + 7, -94, y, 55.6, 56.7, 1, 0.18)


def hinge(sim):
    root = sim.GetPrimAtPath("/root/" + BODY)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    physx(root, "Articulation", "sleepThreshold", 0.0)
    root.CreateAttribute(
        "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, False
    ).Set(True)
    joint = UsdPhysics.RevoluteJoint.Define(sim, "/root/hinge")
    joint.CreateBody0Rel().SetTargets([root.GetPath()])
    joint.CreateBody1Rel().SetTargets(["/root/" + COVER])
    joint.CreateLocalPos0Attr(Gf.Vec3f(mm(PIVOT)))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    joint.CreateAxisAttr("X")
    joint.CreateLowerLimitAttr(-190)
    joint.CreateUpperLimitAttr(0)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(0)
    # Passive hinge drag in Nm per degree/s. No spring or motor torque at rest.
    drive.CreateDampingAttr(0.0011)
    drive.CreateTargetPositionAttr(0)
    drive.CreateTargetVelocityAttr(0)


def folio(view, sim, name, origin, pieces, materials):
    link = xform(view, "/World/Objects/object_0_flat_folder/Model/" + name, ORIGIN + origin)
    rigid = xform(sim, "/root/" + name, ORIGIN + origin)
    for p in (link, rigid):
        UsdGeom.Xformable(p).AddOrientOp().Set(Gf.Quatf(1))
    body = UsdPhysics.RigidBodyAPI.Apply(rigid)
    body.CreateRigidBodyEnabledAttr(True)
    body.CreateKinematicEnabledAttr(False)
    physx(rigid, "RigidBody", "sleepThreshold", 0.0)
    physx(rigid, "ContactReport", "threshold", 0.0)
    rigid.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False).Set(
        False
    )
    parts = []
    for key, material, points in pieces:
        points = np.unique(np.round(points - origin, 7), axis=0)
        solid = trimesh.Trimesh(points * 0.001, hull(points), process=False)
        solid.remove_unreferenced_vertices()
        assert solid.is_volume and solid.is_convex and len(solid.vertices) < 64, key
        solid.density = FINISH[material][-1]
        parts.append(solid.mass_properties)
        paint, surface = materials[material]
        visual = shape(link, key, solid)
        visual.CreateDisplayColorAttr([FINISH[material][0]])
        if key in TILES:
            paint, _ = materials[material + "_print"]
            unwrap(visual, solid, key)
        UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(paint)
        p = shape(rigid, key, solid).GetPrim()
        UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
        physx(p, "Collision", "contactOffset", 0.00025)
        physx(p, "Collision", "restOffset", 0.0)
        physx(p, "ConvexHullCollision", "minThickness", 0.0)
        p.CreateAttribute(
            "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, False
        ).Set(64)
        UsdShade.MaterialBindingAPI.Apply(p).Bind(surface, materialPurpose="physics")
    mass_properties(rigid, parts)


def main():
    artwork()
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects/object_0_flat_folder")
    UsdGeom.Xform.Define(view, "/World/Objects/object_0_flat_folder/Model")
    UsdGeom.Xform.Define(sim, "/root")
    materials = {}
    pen = list(rollerball())
    surfaces = {name: PEN_FINISH[name] for name in sorted({p[1] for p in pen})}
    for name, spec in (surfaces | FINISH).items():
        paint, surface = finish(view, sim, name, spec[:-1])
        if name in ("imprint", "tread"):
            print_surface(view, paint)
        if name in ("linen", "vellum", "sheet", "saddle"):
            # Separate the printed panels from unprinted parts of the same stock.
            textured, _ = finish(view, sim, name + "_print", spec[:-1])
            printed(view, textured)
            materials[name + "_print"] = (textured, surface)
        UsdPhysics.MaterialAPI(surface.GetPrim()).CreateDensityAttr(spec[-1])
        materials[name] = paint, surface
    folio(view, sim, BODY, np.zeros(3), bottom(), materials)
    folio(view, sim, COVER, PIVOT, top(), materials)
    hinge(sim)
    build_body(view, sim, "pen", (PEN, Rotation.from_euler("z", 210, degrees=True)), pen, materials)
    edit = Sdf.BatchNamespaceEdit()
    edit.Add("/World/Objects/pen", "/World/Objects/object_1_insert_pen_pen")
    if not view.GetRootLayer().Apply(edit):
        raise RuntimeError("Cannot assign the pen to its tactile target")
    view.GetRootLayer().Export(str(MODELS / "folder_store_pen.usdc"))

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
    out.Export(str(MODELS / "folder_store_pen_physics.usdc"))


if __name__ == "__main__":
    main()
