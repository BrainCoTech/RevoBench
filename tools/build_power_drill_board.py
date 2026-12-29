"""Build a laminated drill target, a two-sided height gauge and a centre bit.

All dimensions in mm. The board origin is the crosshair on the finished face.
Both stages reference the same closed solids, including the gauge foot.
"""

from contextlib import chdir

import numpy as np
import trimesh
from build_common import MODELS, layer, physx
from PIL import Image, ImageDraw, ImageFont
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ATLAS = 2048
FACE = 800  # central texel boundary, 10 px/mm
RULE_X, RULE_Y = 1800, 1200  # centre of scale at board height, 16 px/mm
INK, PAPER, RED = "#192b35", "#fff6d9", "#cd3022"


def artwork():
    # Quarter-sawn grain with long, slightly wandering pores and dark glue lines
    # on the exposed edges of the laminate.
    rng = np.random.default_rng(43)
    y, x = np.mgrid[:1600, :1600] / 10
    grain = y + 1.5 * np.sin(x / 30 + y / 8) + 0.32 * np.sin(x / 13 + y / 4)
    fibres = rng.normal(size=2048)[(grain * 11).astype(int) % 2048]
    tone = 5 * fibres + 5 * np.sin(4 * grain) + 4 * rng.normal(size=x.shape)
    wood = np.clip([213, 173, 120] + tone[..., None], 0, 255).astype("uint8")
    img = Image.new("RGB", (ATLAS, ATLAS), "#353e44")
    img.paste(Image.fromarray(wood))
    d = ImageDraw.Draw(img)
    for i, color in enumerate(("#b47743", "#e2b77b", "#975936", "#ddae6d", "#b6824a")):
        d.rectangle((0, 1700 + i * 20, 1600, 1719 + i * 20), color)
        d.line((0, 1700 + i * 20, 1600, 1700 + i * 20), "#744126", 2)

    def label(x, y, text, size, color=INK):
        d.text((x, y), text, color, font=ImageFont.load_default(size), anchor="mm")

    def circle(radius, color, width=0):
        r = radius * 10 + width / 2
        box = (FACE - r, FACE - r, FACE + r - 1, FACE + r - 1)
        if width:
            d.ellipse(box, outline=color, width=width)
        else:
            d.ellipse(box, color)

    d.rounded_rectangle((102, 102, 1497, 1497), 44, outline=INK, width=5)
    circle(36, PAPER)
    circle(35, INK, 10)
    for r, color, w in [(20, INK, 16), (10, RED, 14), (5, INK, 10)]:
        circle(r, color, w)
    for i in range(36):
        t = np.deg2rad(i * 10)
        u = np.array([np.cos(t), np.sin(t)])
        d.line([tuple(FACE + length * u) for length in (292 if i % 3 == 0 else 315, 343)], INK, 6)
    for i in (-1, 1):
        end = FACE + i * 434
        d.line((FACE, FACE, end, FACE), INK, 8)
        d.line((FACE, FACE, FACE, end), INK, 8)
        d.rectangle((FACE - 10, FACE + i * 395 - 40, FACE + 9, FACE + i * 395 + 40), RED)
    circle(2.1, RED)
    d.line((768, FACE, 832, FACE), PAPER, 4)
    d.line((FACE, 768, FACE, 832), PAPER, 4)
    label(800, 235, "R   5   /   10   /   20   mm", 43)
    d.rounded_rectangle((560, 1310, 1040, 1420), 10, INK)
    label(800, 1364, "Z    +55   mm", 73, PAPER)

    # Both broad faces use the same mapping. The 55 mm stripe continues
    # around both narrow edges so it can be read from either side.
    x, y = RULE_X, RULE_Y
    d.rectangle((x - 216, 0, x + 216, y), "#e2e6e3")
    for i in range(1, 71):
        h = y - 16 * i
        width = 102 if i % 10 == 0 else 68 if i % 5 == 0 else 39
        for side in (-1, 1):
            d.line((x + side * 208, h, x + side * (208 - width), h), INK, 6 if i % 5 == 0 else 3)
        if i % 10 == 0 and i != 70:
            label(x, h, str(i), 56)
    label(x, 137, "mm", 41)
    h = y - 16 * 55
    d.rectangle((x - 216, h - 14, x + 216, h + 13), RED)
    d.rounded_rectangle((x - 86, h - 44, x + 86, h + 43), 8, RED)
    label(x, h, "55", 84, "white")
    d.rectangle((0, 1850, 1600, 2000), "#53636a")
    img.save(MODELS.parent / "textures/power_drill_board.png")


def finish(stage):
    mat = UsdShade.Material.Define(stage, "/Object/Finish")
    color = UsdShade.Shader.Define(stage, "/Object/Finish/Print")
    color.CreateIdAttr("UsdUVTexture")
    types = Sdf.ValueTypeNames
    color.CreateInput("file", types.Asset).Set(Sdf.AssetPath("../textures/power_drill_board.png"))
    color.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
    uv = UsdShade.Shader.Define(stage, "/Object/Finish/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", types.Token).Set("st")
    color.CreateInput("st", types.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    shader = UsdShade.Shader.Define(stage, "/Object/Finish/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", types.Float).Set(0.53)
    shader.CreateInput("diffuseColor", types.Color3f).ConnectToSource(color.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def texels(name, normal, face):
    x, y, z = face.T
    if name == "panel":
        if abs(normal[2]) > 0.9:
            return FACE - 10 * x, FACE + 10 * y
        return FACE + 10 * (x if abs(normal[1]) > 0.5 else y), 1700 - z * 10
    if name == "rule":
        if abs(normal[1]) > 0.9:
            return RULE_X - np.sign(normal[1]) * (x - 58) * 16, RULE_Y - z * 16
        if abs(normal[2]) < 0.1:
            return 1595 + 0 * y, RULE_Y - z * 16
    return 800 + x, 1900 + y


def solid_mesh(stage, path, solid):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((solid.vertices * 0.001).astype("f")))
    mesh.CreateFaceVertexCountsAttr([3] * len(solid.faces))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(solid.faces.flatten().astype("i")))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy((solid.bounds * 0.001).astype("f")))
    return mesh


def board():
    stage = layer()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Object").GetPrim())
    mat = finish(stage)
    for name, center, size, bevel in (
        ("panel", (0, 0, -5), (150, 150, 10), 1.2),
        ("shoe", (58, 0, 2), (32, 25, 4), 0.7),
        ("rule", (58, 0, 37), (26, 8, 66), 0.45),
    ):
        # Intersect each corner of a cuboid with three edge chamfers.
        corners = np.array(trimesh.creation.box(size).vertices)
        cuts = corners[:, None] - np.sign(corners[:, None]) * np.eye(3) * bevel
        solid = trimesh.convex.convex_hull(cuts.reshape(-1, 3) + center)
        mesh = solid_mesh(stage, "/Object/" + name, solid)
        uv = np.vstack([
            np.column_stack(texels(name, normal, face))
            for normal, face in zip(solid.face_normals, solid.triangles)
        ]) / ATLAS
        uv[:, 1] = 1 - uv[:, 1]
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
        ).Set(Vt.Vec2fArray.FromNumpy(uv.astype("f")))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    save(stage, "power_drill_board")


def drill():
    # The scan ends at the chuck. Fit a short combination drill/countersink
    # coaxially, with the point 32.5 mm beyond the nose. Keep the scan intact.
    stage = layer()
    root = UsdGeom.Xform.Define(stage, "/Object").GetPrim()
    stage.SetDefaultPrim(root)
    root.GetReferences().AddReference("./power_drill.usdc")
    for name, profile, color in (
        ("shank", [(173, 4.5), (197, 4.5), (201, 2.2)], (0.24, 0.28, 0.32)),
        ("pilot", [(201, 2.2), (210, 2.2), (212, 0)], (0.78, 0.47, 0.11)),
    ):
        points = [
            (-x, 101.5 + r * np.cos(t), 32 + r * np.sin(t))
            for x, r in profile
            for t in np.arange(16) * np.pi / 8
        ]
        # Dimensions are measured on the 1.3x drill in the scene.
        solid = trimesh.convex.convex_hull(np.array(points) / 1.3)
        mesh = solid_mesh(stage, "/Object/" + name, solid)
        mat = UsdShade.Material.Define(stage, mesh.GetPath().AppendChild("Metal"))
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.8)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.32)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    save(stage, "power_drill_fitted")


def save(stage, name):
    dest = MODELS / (name + ".usdc")
    existing = Sdf.Layer.FindOrOpen(str(dest)) if dest.exists() else None
    root = stage.GetRootLayer()
    if not existing or existing.ExportToString() != root.ExportToString():
        root.Export(str(dest))


def physics():
    stage = layer()
    source = Sdf.Layer.FindOrOpen(str(MODELS / "pull_jenga_block_physics.usdc"))
    Sdf.CopySpec(source, "/Table", stage.GetRootLayer(), "/Table")
    table = stage.GetPrimAtPath("/Table")
    physx(table, "ContactReport", "threshold", 0.0)
    scene = Usd.Stage.Open(str(MODELS.parent / "scenes/power_drill.usda"))
    for name, model, mass, static, dynamic in (
        ("drill_board", "power_drill_board", 0.35, 0.70, 0.55),
        ("power_drill", "power_drill_fitted", 0.60, 0.95, 0.85),
    ):
        visual = scene.GetPrimAtPath("/World/Objects/" + name)
        body = stage.DefinePrim("/" + name, "Xform")
        for op in UsdGeom.Xformable(visual).GetOrderedXformOps():
            body.CreateAttribute(op.GetOpName(), op.GetTypeName(), custom=False).Set(op.Get())
        body.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray, custom=False).Set(
            visual.GetAttribute("xformOpOrder").Get()
        )
        body.GetReferences().AddReference("./" + model + ".usdc")
        rigid = UsdPhysics.RigidBodyAPI.Apply(body)
        rigid.CreateRigidBodyEnabledAttr(True)
        rigid.CreateKinematicEnabledAttr(False)
        UsdPhysics.MassAPI.Apply(body).CreateMassAttr(mass)
        physx(body, "ContactReport", "threshold", 0.0)
        physx(body, "RigidBody", "sleepThreshold", 0.0)
        body.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False).Set(False)
        surface = UsdShade.Material.Define(stage, body.GetPath().AppendChild("Contact"))
        material = UsdPhysics.MaterialAPI.Apply(surface.GetPrim())
        material.CreateStaticFrictionAttr(static)
        material.CreateDynamicFrictionAttr(dynamic)
        material.CreateRestitutionAttr(0.0)
        for part in Usd.PrimRange(body):
            if not part.IsA(UsdGeom.Mesh):
                continue
            UsdPhysics.CollisionAPI.Apply(part).CreateCollisionEnabledAttr(True)
            scan = part.GetPath().pathString == "/power_drill/geometry/mesh"
            approx = "convexDecomposition" if scan else "convexHull"
            UsdPhysics.MeshCollisionAPI.Apply(part).CreateApproximationAttr(approx)
            if scan:
                # Resolve the thin trigger, rounded grip and battery sole of the scan.
                part.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
                for key, kind, value in (
                    ("maxConvexHulls", Sdf.ValueTypeNames.Int, 64),
                    ("hullVertexLimit", Sdf.ValueTypeNames.Int, 64),
                    ("voxelResolution", Sdf.ValueTypeNames.Int, 4000000),
                    ("errorPercentage", Sdf.ValueTypeNames.Float, 0.5),
                    ("shrinkWrap", Sdf.ValueTypeNames.Bool, True),
                ):
                    part.CreateAttribute("physxConvexDecompositionCollision:" + key, kind, False).Set(value)
            if part.GetName() in ("shank", "pilot"):
                steel = UsdShade.Material.Get(stage, part.GetPath().AppendChild("Metal"))
                metal = UsdPhysics.MaterialAPI.Apply(steel.GetPrim())
                metal.CreateStaticFrictionAttr(0.30)
                metal.CreateDynamicFrictionAttr(0.25)
                metal.CreateRestitutionAttr(0.0)
                UsdShade.MaterialBindingAPI.Apply(part).Bind(steel, materialPurpose="physics")
            else:
                UsdShade.MaterialBindingAPI.Apply(part).Bind(surface, materialPurpose="physics")
    for part in stage.Traverse():
        if part.HasAPI(UsdPhysics.CollisionAPI):
            physx(part, "Collision", "contactOffset", 0.00025)
            physx(part, "Collision", "restOffset", 0.0)
    save(stage, "power_drill_physics")


if __name__ == "__main__":
    artwork()
    board()
    # Resolve relative references while authoring the in-memory layer.
    with chdir(MODELS):
        drill()
        physics()
