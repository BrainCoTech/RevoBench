"""Build the cordless hex driver, charging cradle and tapped fixture, in mm.

Each entry in a parts list is one convex solid. The rendering and collision
layers share its vertices and triangles. The material density of each solid
also determines its contribution to the link mass, centre and inertia.
"""

from math import cos, pi, sin

import numpy as np
import trimesh
from build_open_stapler import finish, plate, shape
from build_common import MODELS, layer, mm, physx, xform
from build_proposal_27_reindex_tubes import hull
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

ZERO = (0, 0, 0)
STAND = (340, 490, 822.65)
DRIVER = (340, 490, 896.8)
FIXTURE = (60, 520, 822.65)
KEY = (0, 0, 129)
HEAD = (0, 0, 78)
YAW = Rotation.from_rotvec([0, 0, 0.15037]).as_matrix()
# Density (kg/m³), linear colour, metalness, roughness and friction pair.
FINISH = {
    "grip": (1090, (0.020, 0.029, 0.035), 0.02, 0.62, 0.95, 0.85),
    "rubber": (1090, (0.014, 0.018, 0.022), 0.01, 0.64, 0.95, 0.85),
    "graphite": (1180, (0.034, 0.049, 0.059), 0.19, 0.34, 0.62, 0.50),
    "petrol": (2700, (0.033, 0.112, 0.127), 0.68, 0.30, 0.34, 0.28),
    "satin": (2700, (0.44, 0.51, 0.56), 0.83, 0.33, 0.33, 0.26),
    "alloy": (2700, (0.54, 0.63, 0.70), 0.86, 0.30, 0.33, 0.26),
    "steel": (7850, (0.45, 0.51, 0.57), 0.89, 0.29, 0.32, 0.26),
    "black_oxide": (7850, (0.094, 0.114, 0.129), 0.83, 0.36, 0.32, 0.26),
    "knurl": (2700, (0.31, 0.38, 0.43), 0.87, 0.35, 0.33, 0.27),
    # Copper-coloured anodised aluminium trim.
    "copper": (2700, (0.89, 0.39, 0.11), 0.79, 0.26, 0.34, 0.28),
    "switch": (1170, (0.86, 0.21, 0.038), 0.04, 0.40, 0.95, 0.85),
    "lamp": (1200, (0.02, 0.77, 0.92), 0.07, 0.24, 0.60, 0.48),
    "cap": (1180, (0.024, 0.033, 0.049), 0.14, 0.41, 0.62, 0.50),
    "scale": (2700, (0.04, 0.05, 0.06), 0.58, 0.29, 0.34, 0.28),
}
TILES = ("grip", "knurl", "switch", "cap", "satin", "scale")


def artwork():
    """Mould texture, rolled checkering, switch legend and laser markings."""
    image = Image.new("RGB", (1536, 1024))
    y, x = np.indices((512, 512))
    rng = np.random.default_rng(391)
    for i, (base, pitch, contrast) in enumerate(((41, 16, 8), (149, 32, 47))):
        a = np.cos(2 * pi * x / pitch) + np.cos(2 * pi * y / pitch)
        h = np.tanh(5 * a)
        grain = base + contrast * (0.4 * h + h * np.sin(2 * pi * (x + y) / pitch))
        grain += rng.normal(0, 1.7, x.shape)
        rgb = np.clip(grain[..., None] + [-7, 0, 5], 0, 255).astype("uint8")
        image.paste(Image.fromarray(rgb), (i * 512, 0))
    grain = np.array(
        [np.interp(np.linspace(0, 5, 512), np.arange(6), row) for row in rng.normal(0, 6, (512, 6))]
    )
    image.paste(Image.fromarray((grain[..., None] + [181, 191, 197]).astype("uint8")), (512, 512))
    draw = ImageDraw.Draw(image)
    draw.rectangle((1024, 0, 1535, 511), "#ed671c")
    draw.arc((1172, 166, 1388, 331), -62, 242, "#fff4df", 20)
    draw.rounded_rectangle((1269, 133, 1291, 240), 10, "#fff4df")
    for y in [385, 419]:
        draw.rounded_rectangle((1132, y, 1428, y + 9), 4, "#963c0a")
    draw.rectangle((0, 512, 511, 1023), "#202a32")
    draw.arc((55, 567, 457, 969), 45, 315, "#485762", 6)
    draw.arc((55, 567, 457, 969), -35, 35, "#ff802c", 9)
    draw.polygon(
        [(268, 631), (174, 784), (248, 784), (227, 896), (347, 733), (269, 733)], "#e4ebe7"
    )
    draw.rectangle((1024, 512, 1535, 1023), "#273439")
    for i in range(32):
        x = 1032 + 16 * i
        draw.rectangle(
            (x - 2, 567, x + 2, 881 if i % 4 == 0 else 722), "#ff8223" if i % 8 == 0 else "#edeeec"
        )
    image.save(MODELS.parent / "textures/fasten_screw.png")


def material(view, sim, name):
    mat, surface = finish(view, sim, name, FINISH[name][1:])
    shader = UsdShade.Shader.Get(view, mat.GetPath().AppendChild("Surface"))
    t = Sdf.ValueTypeNames
    if name == "lamp":
        shader.CreateInput("emissiveColor", t.Color3f).Set(Gf.Vec3f(0.01, 0.42, 0.58))
    if name in TILES:
        reader = UsdShade.Shader.Define(view, mat.GetPath().AppendChild("ST"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", t.String).Set("st")
        tex = UsdShade.Shader.Define(view, mat.GetPath().AppendChild("Print"))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", t.Asset).Set(Sdf.AssetPath("../textures/fasten_screw.png"))
        tex.CreateInput("sourceColorSpace", t.Token).Set("sRGB")
        tex.CreateInput("st", t.Float2).ConnectToSource(reader.CreateOutput("result", t.Float2))
        shader.GetInput("diffuseColor").ConnectToSource(tex.CreateOutput("rgb", t.Float3))
    return mat, surface


def texture(mesh, solid, name):
    v = (solid.vertices * 1000)[solid.faces]
    x, y, z = v.transpose(2, 0, 1)
    if name == "switch":
        x, _, z = (v @ YAW).transpose(2, 0, 1)
        u, w = 0.5 - x / 19, 0.5 + z / 25
    elif name == "cap":
        u, w = 0.5 - x / 34, 0.5 - y / 34
    elif name == "satin":
        u = 0.5 + (x + y) / 320
        w = 0.5 + (z - 30 + 0.5 * y) / 128
    else:
        u = 0.5 + np.arctan2(y, x) / (2 * pi)
        u -= np.round(u - u[:, :1])
        w = (z - z.min()) / np.ptp(z)
    i = TILES.index(name)
    uv = np.stack((u, w), axis=-1).reshape(-1, 2)
    uv = (np.clip(uv, 0.006, 0.994) + [i % 3, 1 - i // 3]) / [3, 2]
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    st.Set(Vt.Vec2fArray.FromNumpy(uv.astype("f")))


def turned(*profile, n=64):
    return np.array(
        [(r * cos(a), r * sin(a), z) for z, r in profile for a in np.arange(n) * 2 * pi / n]
    )


def band(radius, lo, hi, edge=0.35, n=48):
    return turned(
        (lo, radius - edge), (lo + edge, radius), (hi - edge, radius), (hi, radius - edge), n=n
    )


def ring(name, finish_name, profile, count=16, arc=4, offset=ZERO):
    """Convex sectors leave an open bore. Six sectors form a hex socket."""
    for i in range(count):
        a, b = 2 * pi * np.array([i, i + 1]) / count
        points = []
        for z, inside, outside in profile:
            points.extend((inside * cos(t), inside * sin(t), z) for t in (a, b))
            points.extend(
                (outside * cos(t), outside * sin(t), z) for t in np.linspace(a, b, arc + 1)
            )
        yield f"{name}_{i:02}", finish_name, np.add(points, offset)


def housing():
    yield "nose", "graphite", turned((-7, 12), (-1, 16.8), (0, 17))
    yield "seat", "petrol", band(19.5, 0, 12, 1.0)
    yield "index_band", "copper", band(19.8, 12, 13.6, 0.26)
    yield "clutch", "scale", band(20.2, 13.6, 24, 0.6)
    yield "collar", "alloy", band(20.3, 24, 26.2, 0.45)
    yield "lower_shell", "petrol", turned((26.2, 19.8), (27, 20.4), (37, 20.4), (39, 20), n=48)
    yield "grip", "grip", band(20, 39, 115, 0.65, n=60)
    # A flat pocket behind the translating trigger allows the entire switch stroke.
    barrel = band(20, 115, 143, 0.65, n=60)
    barrel[:, 1] = np.minimum(barrel[:, 1], 14)
    yield "trigger_housing", "graphite", barrel @ YAW.T
    yield "light_bezel", "alloy", band(20.1, 143, 144.5, 0.25)
    yield "status_led", "lamp", band(19.9, 144.5, 147.5, 0.32)
    yield "end_bell", "petrol", turned((147.5, 19.7), (148, 20), (155, 20), (157, 18), n=48)
    yield "lip", "alloy", band(17.5, 157, 158.5, 0.34)
    yield "charge_mark", "cap", band(16.3, 158.5, 160, 0.6)


def button():
    for label, mat, w, h, lo, hi, b in (
        ("boot", "rubber", 22, 27, 17.8, 19.5, 0.4),
        ("key", "switch", 19, 25, 19.5, 22.4, 0.9),
    ):
        blank = plate(-w / 2, w / 2, h, lo, hi, 5, b)
        yield label, mat, blank[:, [0, 2, 1]] @ YAW.T


def spindle():
    yield "bearing", "black_oxide", band(10.7, -10, -7.1)
    yield "chuck", "knurl", band(11.6, -23, -10, 1)
    yield "ferrule", "alloy", band(10.5, -25, -23)
    yield "retainer", "black_oxide", band(9.7, -27, -25)
    yield "hex_bit", "steel", turned((-54, 5.3), (-51.4, 7.75), (-27, 7.75), n=6)


def stand():
    yield "pad", "rubber", plate(-49, 49, 98, 0, 3, 16, 0.7)
    yield "plinth", "petrol", plate(-52, 52, 104, 3, 14, 19, 2)
    yield "inlay", "satin", plate(-49, 49, 98, 14, 16, 16, 0.65)
    yield "foot", "graphite", band(38, 16, 19, 0.9)
    yield from ring(
        "cup", "graphite", [(19, 17.8, 36), (22, 17.8, 36), (71, 17.8, 30), (74, 17.8, 29)]
    )
    yield from ring("rim", "alloy", [(74, 21.4, 29), (82, 21.4, 29), (87, 24.5, 28)])
    yield from ring("liner", "petrol", [(87, 24.5, 28), (89, 25.5, 27.5)])
    for i in range(3):
        yield (
            f"charge_{i}",
            "lamp" if i != 2 else "graphite",
            (plate(-2.2, 2.2, 2, 16, 16.6, 0.84, 0.15, 43) + [7 * (i - 1), 0, 0]),
        )


def socket(name, material, z, r, hole, height, offset=ZERO):
    yield from ring(
        name,
        material,
        [
            (z, hole, r),
            (z + height - 1, hole, r),
            (z + height, hole + 1, r - 1),
        ],
        count=6,
        arc=10,
        offset=offset,
    )


def block():
    yield "sole", "rubber", plate(-76, 76, 121, 0, 3, 13, 0.75)
    yield "flange", "petrol", plate(-80, 80, 129, 3, 12, 15, 1.7)
    yield "gasket", "graphite", plate(-72, 72, 116, 12, 14, 12, 0.45)
    # Four pieces of the casting surround the through bore, including its liner.
    for i, sign in enumerate((-1, 1)):
        wing = plate(20, 68, 106, 14, 49, 5, 1.5)
        wing[:, 0] = np.where(wing[:, 0] < 26, 20, wing[:, 0]) * sign
        yield f"jaw_{i}", "satin", wing
        bridge = plate(-20, 20, 33, 14, 49, 2, 1.5, 36.5)
        bridge[:, 0] = np.sign(bridge[:, 0]) * 20
        bridge[:, 1] = np.where(bridge[:, 1] < 24, 20, bridge[:, 1]) * sign
        yield f"bridge_{i}", "satin", bridge
    for i in range(4):
        for j in range(4):
            t = pi * (2 * j + 1) / 16
            points = []
            for a in (t - pi / 16, t + pi / 16):
                d = np.array([cos(a), sin(a)])
                for radius in (9.6, 20 / max(d)):
                    points.extend([(*d * radius, z) for z in (14, 49)])
            rot = Rotation.from_rotvec([0, 0, i * pi / 2])
            yield f"boss_{i}_{j}", "satin", rot.apply(points)
    yield from ring("insert", "petrol", [(49, 9.6, 21.5), (51, 9.6, 21.5), (53, 9.6, 19.5)])
    yield from ring("countersink", "copper", [(53, 9.6, 18), (54, 10.6, 17)])
    for i, (x, y) in enumerate([(-52, 38), (-52, -38), (52, -38), (52, 38)]):
        pos = (x, y, 0)
        yield f"stud_{i}", "steel", band(6.5, 49, 50, 0.2, 24) + pos
        yield from socket(f"cap_{i}", "black_oxide", 50, 5.8, 2.7, 3.0, pos)


def screw():
    yield "pilot", "black_oxide", turned((-37, 4.9), (-36.3, 6), (0, 6), n=48)
    # A single-start right-hand helix. Each flank spans one facet of the root.
    for i in range(24 * 4 + 16):
        points = []
        for j in (i, i + 1):
            a, z = j * 2 * pi / 24, -29.6 + j * 6 / 24
            for r, dz in ((6, -1.5), (8.15, -0.34), (8.15, 0.34), (6, 1.5)):
                points.append((r * cos(a), r * sin(a), z + dz))
        yield f"thread_{i:03}", "steel", points
    yield "head", "steel", turned((0, 12.4), (0.8, 13.5), (4, 13.5))
    yield from socket("socket", "steel", 4, 13.5, 8.35, 8)


def carriage():
    yield from ring("bearing", "steel", [(-37, 6.4, 8.8), (-31.5, 6.4, 8.8)])


def shading(solid, label):
    # Keep the internal sector cuts out of the turned surface's shading.
    # The six socket flats and the nose of the driver have sharp edges.
    faces = solid.face_normals
    normals = solid.vertex_normals[solid.faces]
    flat = np.max(abs(faces), axis=1) > 0.99999
    if label == "hex_bit" or label.startswith(("thread_", "bridge_")):
        flat[:] = True
    if label.startswith(
        ("cup_", "rim_", "liner_", "insert_", "countersink_", "socket_", "cap_", "bearing_", "head")
    ):
        p = solid.vertices[solid.faces, :2]
        if label.startswith("cap_"):
            p = p - np.sign(p) * [0.052, 0.038]
        side = (p.mean(axis=1) * faces[:, :2]).sum(axis=1) > 0.001
        slopes = faces[side, 2, None, None]
        radial = p[side] / np.linalg.norm(p[side], axis=2, keepdims=True)
        normals[side, :, :2] = radial * np.sqrt(np.maximum(0, 1 - slopes**2))
        normals[side, :, 2:] = slopes
        flat = ~side
    normals[flat] = faces[flat, None]
    return Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3).astype("f"))


def body(display, rigid, parts, materials):
    props = []
    for label, name, points in parts():
        vertices = np.unique(np.round(points, 7), axis=0)
        solid = trimesh.Trimesh(vertices * 0.001, hull(vertices), process=False)
        solid.remove_unreferenced_vertices()
        solid.density = FINISH[name][0]
        props.append(solid.mass_properties)
        mat, surface = materials[name]
        visual = shape(display, label, solid)
        visual.CreateDisplayColorAttr([FINISH[name][1]])
        visual.CreateNormalsAttr(shading(solid, label))
        visual.SetNormalsInterpolation("faceVarying")
        UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(mat)
        if name in TILES:
            texture(visual, solid, name)
        prim = shape(rigid, label, solid).GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        physx(prim, "Collision", "contactOffset", 0.00025)
        physx(prim, "Collision", "restOffset", 0.0)
        physx(prim, "ConvexHullCollision", "minThickness", 0.0)
        prim.CreateAttribute(
            "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, custom=False
        ).Set(255)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(surface, materialPurpose="physics")
    rb = UsdPhysics.RigidBodyAPI.Apply(rigid)
    rb.CreateRigidBodyEnabledAttr(True)
    rb.CreateKinematicEnabledAttr(False)
    physx(rigid, "RigidBody", "sleepThreshold", 0.0)
    rigid.CreateAttribute(
        "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, custom=False
    ).Set(False)
    physx(rigid, "ContactReport", "threshold", 0.0)
    mass = sum(p.mass for p in props)
    center = sum(p.mass * p.center_mass for p in props) / mass
    tensor = np.zeros((3, 3))
    for p in props:
        r = p.center_mass - center
        tensor += p.inertia + p.mass * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    values, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    m = UsdPhysics.MassAPI.Apply(rigid)
    m.CreateMassAttr(mass)
    m.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
    m.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))
    print(rigid.GetPath(), mass, center, values)


def joint(sim, path, parent, child, frame, stiffness, damping, force, travel=None):
    cls = UsdPhysics.PrismaticJoint if travel else UsdPhysics.RevoluteJoint
    j = cls.Define(sim, path)
    base = path.rpartition("/")[0]
    j.CreateBody0Rel().SetTargets([f"{base}/{parent}"])
    j.CreateBody1Rel().SetTargets([f"{base}/{child}"])
    j.CreateLocalPos0Attr(Gf.Vec3f(mm(frame)))
    if travel:
        j.CreateLowerLimitAttr(-travel)
        j.CreateUpperLimitAttr(0)
    j.CreateAxisAttr("Y" if child == "power_button" else "Z")
    if child == "power_button":
        q = Gf.Quatf(*np.roll(Rotation.from_matrix(YAW).as_quat(), 1))
        j.CreateLocalRot0Attr(q)
        j.CreateLocalRot1Attr(q)
    drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear" if travel else "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(stiffness)
    drive.CreateDampingAttr(damping)
    drive.CreateMaxForceAttr(force)
    drive.CreateTargetPositionAttr(0)
    drive.CreateTargetVelocityAttr(0)


def main():
    artwork()
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    materials = {name: material(view, sim, name) for name in FINISH}
    for name, path, origin, links in [
        ("screwdriver_stand", "/ScrewdriverStand", STAND, [("", ZERO, stand)]),
        (
            "electric_screwdriver",
            "/ElectricScrewdriver",
            DRIVER,
            [("body", ZERO, housing), ("power_button", KEY, button), ("spindle", ZERO, spindle)],
        ),
        (
            "workpiece",
            "/ScrewWorkpiece",
            FIXTURE,
            [("base", ZERO, block), ("carriage", HEAD, carriage), ("screw", HEAD, screw)],
        ),
    ]:
        root = f"/World/Objects/{name}"
        obj = xform(view, root, origin)
        model = UsdGeom.Xform.Define(view, root + "/Model").GetPrim()
        assembly = xform(sim, path, origin)
        if len(links) > 1:
            UsdPhysics.ArticulationRootAPI.Apply(assembly)
            physx(assembly, "Articulation", "sleepThreshold", 0.0)
            assembly.CreateAttribute(
                "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, custom=False
            ).Set(True)
        for part, frame, parts in links:
            if part:
                link = xform(view, root + "/Model/" + part, frame)
                rigid = xform(sim, path + "/" + part, frame)
            else:
                link, rigid = obj, assembly
            UsdGeom.Xformable(link).AddOrientOp().Set(Gf.Quatf(1))
            body(link if part else model, rigid, parts, materials)
    joint(
        sim, "/ElectricScrewdriver/button_joint", "body", "power_button", KEY, 1800, 8, 30, 0.0036
    )
    joint(sim, "/ElectricScrewdriver/spindle_joint", "body", "spindle", ZERO, 0, 0.004363323, 2)
    joint(sim, "/ScrewWorkpiece/screw_depth", "base", "carriage", HEAD, 6000, 180, 300, 0.024)
    joint(sim, "/ScrewWorkpiece/screw_spin", "carriage", "screw", ZERO, 0, 0.00020944, 0.5)
    view.GetRootLayer().Export(str(MODELS / "fasten_screw.usdc"))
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
    out.Export(str(MODELS / "fasten_screw_physics.usdc"))


if __name__ == "__main__":
    main()
