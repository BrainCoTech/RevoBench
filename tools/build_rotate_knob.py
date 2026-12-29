"""Build the spring-return panel in mm. View from -X, with +Z at twelve o'clock.

Run with usd-core, Pillow, NumPy, SciPy and trimesh. Both stages reference the
same convex solids. Engraving, knurl and the two flush index inlays are UV art.
"""

from math import cos, pi, radians, sin
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

ASSETS = Path(__file__).resolve().parents[1] / "src/revobench"
PIVOT = Gf.Vec3d(0.020, 0.58534, 0.9725)
# Linear display colour, metallic, roughness.
FINISH = {
    "Frame": ((0.056, 0.09, 0.13), 0.55, 0.38),
    "Steel": ((0.58, 0.67, 0.73), 0.83, 0.25),
    "Satin": ((0.29, 0.35, 0.42), 0.74, 0.31),
    "Black": ((0.018, 0.025, 0.036), 0.22, 0.36),
    "Scale": ((0.52, 0.59, 0.62), 0.34, 0.4),
    "Grip": ((0.041, 0.053, 0.067), 0.32, 0.46),
    "Index": ((0.025, 0.034, 0.05), 0.22, 0.34),
    "Skirt": ((0.034, 0.042, 0.056), 0.25, 0.37),
}
# Pixel centre and half-width of each square tile, then its radius in mm.
ART = {
    "Scale": (1024, 1024, 1024, 136),
    "Skirt": (2560, 512, 512, 85),
    "Index": (2560, 1536, 512, 37),
}


def artwork():
    rng = np.random.default_rng(67)
    grain = np.array(
        [
            np.interp(np.linspace(0, 7, 2048), np.arange(8), row)
            for row in rng.normal(0, 4, (2048, 8))
        ]
    )
    atlas = Image.new("RGB", (3072, 2560))
    atlas.paste(Image.fromarray((grain[..., None] + [182, 193, 201]).astype("uint8")))
    d = ImageDraw.Draw(atlas)
    white, ink, amber, blue = "#fff9e7", "#142434", "#ff6411", "#51eadb"

    def point(angle, radius):
        return (1024 - radius * sin(radians(angle)), 1024 - radius * cos(radians(angle)))

    def label(xy, text, size, color):
        d.text(
            xy,
            text,
            color,
            ImageFont.load_default(size),
            anchor="mm",
            stroke_width=max(1, size // 45),
            stroke_fill=color,
        )

    for radius, color in [(981, "#f1f6f8"), (970, ink), (942, "#627487"), (937, ink)]:
        d.ellipse((1024 - radius, 1024 - radius, 1024 + radius, 1024 + radius), color)
    d.arc((252, 252, 1796, 1796), 180, 360, "#a2b3c2", 5)
    d.arc((252, 252, 1796, 1796), 232, 238, amber, 106)
    for angle in range(-90, 91, 5):
        major = angle % 30 == 0
        color = blue if angle == 0 else ink if angle == 35 else white
        d.line(
            (point(angle, 661), point(angle, 774 if major else 739 if angle % 10 == 0 else 715)),
            color,
            22 if major else 10,
        )
        if major:
            label(point(angle, 858), str(angle) + ("°" if angle == 0 else ""), 85, color)
    for angle, color in [(0, blue), (35, amber)]:
        d.polygon([point(angle, 639), point(angle - 2, 670), point(angle + 2, 670)], color)
    label((1024, 1732), "SPRING RETURN", 55, white)
    d.rounded_rectangle((850, 1801, 1198, 1914), 21, fill=amber)
    label((1024, 1856), "35°", 85, ink)

    for name, start in [("Index", -38), ("Skirt", -322)]:
        x, y, w, _ = ART[name]
        d.rectangle((x - w, y - w, x + w, y + w), "#222e3b")
        for r in range(40, 485, 6):
            d.ellipse((x - r, y - r, x + r, y + r), outline="#303e4e", width=2)
        d.ellipse((x - 457, y - 457, x + 457, y + 457), outline="#83929e", width=4)
        for width, end, col in [(61, 483, white), (44, 475, amber)]:
            d.polygon(
                [
                    (x - width, y + start),
                    (x - width, y - 401),
                    (x, y - end),
                    (x + width, y - 401),
                    (x + width, y + start),
                ],
                col,
            )
        if name == "Index":
            d.ellipse((x - 97, y - 97, x + 97, y + 97), "#101821", "#9eaab4", 9)
            d.ellipse((x - 55, y - 55, x + 55, y + 55), "#4c5963")

    # Diamond cuts over broad straight flutes, periodic at the seam.
    y, x = np.indices((512, 3072))
    u, v = x * (2 * pi / 32), y * (2 * pi / 24)
    diamond = np.abs(np.cos(u) + np.cos(v))
    light = 44 + 10 * np.cos(u / 3) + 17 * (diamond > 0.4) + 9 * np.sin(v) * np.sign(np.cos(u))
    atlas.paste(Image.fromarray((light[..., None] + [-5, 0, 6]).astype("uint8")), (0, 2048))
    atlas.save(ASSETS / "textures/rotate_knob.png")


def material(root, name):
    stage = root.GetStage()
    path = f"{root.GetPath()}/Looks/{name}"
    mat = UsdShade.Material.Get(stage, path)
    if mat:
        return mat
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    t = Sdf.ValueTypeNames
    rgb, metal, rough = FINISH[name]
    color = shader.CreateInput("diffuseColor", t.Color3f)
    color.Set(Gf.Vec3f(*rgb))
    shader.CreateInput("metallic", t.Float).Set(metal)
    shader.CreateInput("roughness", t.Float).Set(rough)
    if name in ART or name == "Grip":
        st = UsdShade.Shader.Define(stage, path + "/UV")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", t.String).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Print")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", t.Asset).Set(Sdf.AssetPath("../textures/rotate_knob.png"))
        tex.CreateInput("sourceColorSpace", t.Token).Set("sRGB")
        tex.CreateInput("st", t.Float2).ConnectToSource(st.CreateOutput("result", t.Float2))
        color.ConnectToSource(tex.CreateOutput("rgb", t.Float3))
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", t.Token))
    return mat


def solid(body, name, finish, points):
    points = np.asarray(points)
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    mesh = UsdGeom.Mesh.Define(body.GetStage(), body.GetPath().AppendChild(name))
    mesh.AddScaleOp().Set(Gf.Vec3f(0.001))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype("f")))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype("i")))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*v) for v in [points.min(0), points.max(0)]])
    mesh.CreateDisplayColorAttr([FINISH[finish][0]])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material(body, finish))
    if finish in ART or finish == "Grip":
        x, y, z = points[faces.ravel()].T
        if finish == "Grip":
            u = (np.arctan2(y, z) / (2 * pi) + 0.5).reshape(-1, 3)
            seam = np.ptp(u, axis=1) > 0.5
            u[seam] += u[seam] < 0.5
            uv = np.c_[u.ravel(), 0.006 + 0.188 * (x - x.min()) / np.ptp(x)]
        else:
            cx, cy, half, radius = ART[finish]
            uv = np.c_[(cx - y * half / radius) / 3072, 1 - (cy - z * half / radius) / 2560]
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
        )
        st.Set(Vt.Vec2fArray.FromNumpy(uv.astype("f")))


def lathe(body, name, finish, profile, y=0, z=0, sides=48):
    angles = np.arange(sides) * (2 * pi / sides)
    solid(
        body,
        name,
        finish,
        [(x, y + r * sin(a), z + r * cos(a)) for x, r in profile for a in angles],
    )


def panel(body, name, finish, front, back, half_y, half_z, center, radius, bevel):
    points = []
    for x, cut in [(front, bevel), (front + bevel, 0), (back - bevel, 0), (back, bevel)]:
        for sy in (-1, 1):
            for sz in (-1, 1):
                for a in np.linspace(0, pi / 2, 6):
                    y = half_y - radius + (radius - cut) * sin(a)
                    z = half_z - radius + (radius - cut) * cos(a)
                    points.append((x, sy * y, center + sz * z))
    solid(body, name, finish, points)


def board(body):
    panel(body, "Foot", "Frame", -24, 62, 150, 6, -144, 6, 2)
    panel(body, "Housing", "Frame", 5, 43, 141, 139, 1, 14, 4)
    panel(body, "Fascia", "Scale", 0, 5, 133, 133, 0, 11, 1.5)
    for i, (y, z) in enumerate([(s * 118, t * 118) for s in (-1, 1) for t in (-1, 1)]):
        lathe(body, f"Washer_{i}", "Black", [(-1, 7), (0, 7)], y, z, 24)
        lathe(body, f"Head_{i}", "Steel", [(-3, 4.6), (-2, 5.5), (-1, 5.5)], y, z, 24)
        lathe(body, f"Socket_{i}", "Black", [(-3.2, 2.8), (-3, 2.8)], y, z, 6)
    lathe(body, "Bezel", "Steel", [(-4, 85), (-2, 87), (0, 87)])
    lathe(body, "Bearing", "Black", [(-6, 83), (-4, 83)])


def rotor(body):
    lathe(body, "Shaft", "Steel", [(-8, 13), (-6.8, 13)])
    lathe(body, "Pointer", "Skirt", [(-13, 80), (-11, 82), (-8, 82)])
    lathe(body, "Bushing", "Satin", [(-19, 44), (-16, 47), (-13, 47)])
    lathe(body, "Hub", "Black", [(-26, 33), (-19, 33)])
    lathe(body, "RearBand", "Steel", [(-30, 40), (-27, 40), (-26, 39)])
    lathe(body, "Knurl", "Grip", [(-80, 40), (-30, 40)], sides=64)
    lathe(body, "Lip", "Satin", [(-84, 37), (-81, 40), (-80, 40)])
    lathe(body, "Cap", "Index", [(-85, 35), (-84, 36)])


def stage(path):
    model = Usd.Stage.CreateInMemory()
    model.SetDefaultPrim(UsdGeom.Xform.Define(model, path).GetPrim())
    UsdGeom.SetStageUpAxis(model, "Z")
    UsdGeom.SetStageMetersPerUnit(model, 1.0)
    return model


def physx(prim, api, name, value):
    prim.AddAppliedSchema(f"Physx{api}API")
    t = {
        bool: Sdf.ValueTypeNames.Bool,
        float: Sdf.ValueTypeNames.Float,
        int: Sdf.ValueTypeNames.Int,
    }[type(value)]
    prim.CreateAttribute(f"physx{api}:{name}", t, custom=False).Set(value)


def mount(sim, model, path, density):
    body = sim.OverridePrim(path)
    rigid = UsdPhysics.RigidBodyAPI.Apply(body)
    rigid.CreateRigidBodyEnabledAttr(True)
    rigid.CreateKinematicEnabledAttr(False)
    physx(body, "RigidBody", "disableGravity", False)
    physx(body, "RigidBody", "sleepThreshold", 0.0)
    physx(body, "ContactReport", "threshold", 0.0)
    triangles = []
    for prim in model.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get(), dtype=float) * 0.001
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        triangles.append(points[indices])
        shape = sim.OverridePrim(body.GetPath().AppendChild(prim.GetName()))
        UsdPhysics.CollisionAPI.Apply(shape).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(shape).CreateApproximationAttr("convexHull")
        physx(shape, "Collision", "contactOffset", 0.00025)
        physx(shape, "Collision", "restOffset", 0.0)
        physx(shape, "ConvexHullCollision", "hullVertexLimit", 192)
        finish = "Grip" if prim.GetName() == "Knurl" else "Metal"
        mat = UsdShade.Material.Get(sim, "/knob/Materials/" + finish)
        UsdShade.MaterialBindingAPI.Apply(shape).Bind(mat, materialPurpose="physics")
    # Both assemblies are symmetric about their principal planes. Use the
    # bulk density of each assembly including the hollow spaces inside it.
    props = trimesh.triangles.mass_properties(np.concatenate(triangles), density=density)
    mass = UsdPhysics.MassAPI.Apply(body)
    mass.CreateMassAttr(float(props.mass))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*props.center_mass))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*np.diag(props.inertia)))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1))


def physics(panel_model, knob_model):
    sim = stage("/knob")
    for name, static, dynamic in [("Metal", 0.30, 0.22), ("Grip", 0.90, 0.80)]:
        mat = UsdShade.Material.Define(sim, "/knob/Materials/" + name)
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(dynamic)
        api.CreateRestitutionAttr(0.0)
    mount(sim, panel_model, "/knob/knob_board", 800)
    mount(sim, knob_model, "/knob/link_0", 900)

    base = UsdPhysics.FixedJoint.Define(sim, "/knob/root_joint")
    base.CreateBody1Rel().SetTargets(["/knob/knob_board"])
    base.CreateLocalPos0Attr(Gf.Vec3f(PIVOT))
    UsdPhysics.ArticulationRootAPI.Apply(base.GetPrim())
    # The articulation has its own sleep test, separate from each link.
    physx(base.GetPrim(), "Articulation", "sleepThreshold", 0.0)
    hinge = UsdPhysics.RevoluteJoint.Define(sim, "/knob/joints/joint_0")
    hinge.CreateBody0Rel().SetTargets(["/knob/knob_board"])
    hinge.CreateBody1Rel().SetTargets(["/knob/link_0"])
    hinge.CreateAxisAttr("X")
    hinge.CreateLocalRot0Attr(Gf.Quatf(0, 0, 0, 1))
    hinge.CreateLocalRot1Attr(Gf.Quatf(0, 0, 0, 1))
    hinge.CreateLowerLimitAttr(-90)
    hinge.CreateUpperLimitAttr(90)
    # USD angular drive coefficients are per degree. The neutral torsion
    # spring supplies 0.034 Nm at 35 degrees and never changes its setpoint.
    spring = UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular")
    spring.CreateTypeAttr("force")
    spring.CreateTargetPositionAttr(0)
    spring.CreateTargetVelocityAttr(0)
    spring.CreateStiffnessAttr(radians(0.055))
    spring.CreateDampingAttr(radians(0.013))
    spring.CreateMaxForceAttr(0.20)

    table = sim.DefinePrim("/Table")
    physx(table, "ContactReport", "threshold", 0.0)
    layer = Sdf.Layer.CreateAnonymous()
    layer.TransferContent(sim.GetRootLayer())
    for path, ref in [
        ("/knob", Sdf.Reference("./rotate_knob.usdc")),
        ("/knob/knob_board", Sdf.Reference("./rotate_knob_board.usdc")),
        ("/Table", Sdf.Reference("./stack_blocks_physics.usdc", "/Table")),
    ]:
        layer.GetPrimAtPath(path).referenceList.prependedItems = [ref]
    layer.Export(str(ASSETS / "models/rotate_knob_physics.usdc"))


def main():
    artwork()
    panel_model = stage("/knob_board")
    knob_model = stage("/knob")
    face = panel_model.GetDefaultPrim()
    knob = UsdGeom.Xform.Define(knob_model, "/knob/link_0").GetPrim()
    for prim in (face, knob):
        UsdGeom.Xformable(prim).AddTranslateOp().Set(PIVOT)
    board(face)
    rotor(knob)
    panel_model.GetRootLayer().Export(str(ASSETS / "models/rotate_knob_board.usdc"))
    knob_model.GetRootLayer().Export(str(ASSETS / "models/rotate_knob.usdc"))
    physics(panel_model, knob_model)


if __name__ == "__main__":
    main()
