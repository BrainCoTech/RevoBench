"""Build the square gauge and its through-bored jig. All drawings are in mm."""

from itertools import product

import numpy as np
import trimesh
from build_common import MODELS, layer, physx
from build_stack_blocks import add_mesh
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

EDGE = 0.9
ALUMINIUM = 2700
WALL = 1.5
AMBER = (255, 134, 16)
SILVER = (218, 229, 234)
INK = (20, 34, 45)
# Transforms are at the bar and bore centres. Local -Z is the insertion
# direction, +X is up on the fixture. The last three values describe the atlas.
PARTS = {
    "peg": ((-240, 400, 922.65), (-10, 180), 44, 248, 12),
    "hole": ((-20, 410, 942.65), (-18, -90), 160, 304, 7),
}


def hull(points):
    shape = trimesh.convex.convex_hull(np.array(points) * 0.001)
    shape.density = ALUMINIUM
    return shape


def stock():
    # Split at the change in surface finish. The two end chamfers and the
    # eight-sided perimeter are independent of this internal cut.
    for name, sign, friction in (("shaft", -1, (0.25, 0.20)), ("grip", 1, (0.80, 0.70))):
        points = []
        for i, j in product((-1, 1), repeat=2):
            for z in (-20, sign * (100 - EDGE)):
                points.extend([(20 * i, (20 - EDGE) * j, z), ((20 - EDGE) * i, 20 * j, z)])
            points.append(((20 - EDGE) * i, (20 - EDGE) * j, sign * 100))
        yield name, hull(points), friction


def jig():
    # Four mitred walls meet on the diagonals. The 46 mm horizontal bore
    # runs straight between the two 0.9 mm rim breaks.
    points = []
    for i in (-1, 1):
        for z, outer, inner in [
            (-38, 61, 23 + EDGE),
            (-38 + EDGE, 62 - (1 - EDGE), 23),
            (-37, 62, 23),
            (37, 62, 23),
            (38 - EDGE, 62 - (1 - EDGE), 23),
            (38, 61, 23 + EDGE),
        ]:
            points.extend(
                [
                    (i * inner, inner, z),
                    (i * (outer - 6), outer, z),
                    (i * (outer - 3), outer - 3, z),
                ]
            )
    for k in range(4):
        yield f"wall{k}", hull(points), (0.30, 0.25)
        points = [(-y, x, z) for x, y, z in points]

    # Tapered pedestal and a wide foot milled flat on the underside. Both
    # belong to the same free body as the socket. X is height above the desk.
    for name, levels in (
        ("pedestal", [(-104, 61, 37), (-62, 50, 34)]),
        ("foot", [(-120, 75, 51), (-119, 76, 52), (-106, 76, 52), (-104, 74, 50)]),
    ):
        points = []
        for x, width, length in levels:
            for i, j in product((-1, 1), repeat=2):
                points.extend(
                    [(x, i * width, j * (length - 6)), (x, i * (width - 6), j * length)]
                )
        yield name, hull(points), (0.30, 0.25)


def dynamics(body, name, shapes):
    rb = UsdPhysics.RigidBodyAPI.Apply(body)
    rb.CreateRigidBodyEnabledAttr(True)
    rb.CreateKinematicEnabledAttr(False)
    physx(body, "RigidBody", "sleepThreshold", 0.0)
    physx(body, "ContactReport", "threshold", 0.0)
    body.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False).Set(False)
    mass = sum(s.mass for s in shapes)
    inertia = sum(s.moment_inertia for s in shapes)
    center = sum(s.mass * s.center_mass for s in shapes) / mass
    for s in shapes:
        d = s.center_mass - center
        inertia += s.mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    if name == "peg":
        # Sealed square extrusion with flush end plates. The internal air
        # space affects mass and inertia but has no accessible contact faces.
        cavity = trimesh.creation.box((np.array([40, 40, 200]) - 2 * WALL) * 0.001)
        cavity.density = ALUMINIUM
        mass -= cavity.mass
        inertia -= cavity.moment_inertia
    api = UsdPhysics.MassAPI.Apply(body)
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*np.diag(inertia)))
    api.CreatePrincipalAxesAttr(Gf.Quatf(1))


def collider(mesh, friction):
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)
    mat = UsdShade.Material.Define(prim.GetStage(), prim.GetPath().AppendChild("Finish"))
    surface = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    surface.CreateStaticFrictionAttr(friction[0])
    surface.CreateDynamicFrictionAttr(friction[1])
    surface.CreateRestitutionAttr(0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")


def texture(name):
    """Side elevation and end view share one atlas. Marks are flush with the metal."""
    _, _, width, height, scale = PARTS[name]
    x, v = np.meshgrid(
        (np.arange(width * scale) + 0.5) / scale - width / 2,
        (np.arange(height * scale) + 0.5) / scale,
    )
    z = v - 2
    y = v - (height - width / 2)
    top = v > height - width
    rng = np.random.default_rng(27)
    rgb = np.empty((*x.shape, 3))
    if name == "peg":
        rgb[:] = (189, 201, 209)
        # A fine diamond-cut grip above the brushed measuring shaft.
        grip = (z >= 80) & (z < 196)
        diamond = np.cos(2.7 * (x + z)) + np.cos(2.7 * (x - z))
        rgb[grip] = np.array([70, 123, 150]) + diamond[grip, None] * 13
        rgb[(abs(z - 83) < 1) | (abs(z - 193) < 1)] = INK
        rgb[abs(z - 69) < 3.5] = INK
        rgb[abs(z - 69) < 2] = AMBER
        ticks = (abs(x) < np.where(z % 10 < 5, 5, 2.5)) & (abs(z % 5 - 2.5) < 0.28)
        rgb[ticks & (z < 65)] = INK
        r = np.hypot(x, y - 9)
        rgb[r < 5] = INK
        rgb[r < 3.8] = AMBER
        rgb[(abs(x) < 0.7) & (y > 14)] = INK
    else:
        rgb[:] = (49, 63, 77)
        rim = np.maximum(abs(x), abs(y))
        rgb[top & (rim < 32)] = INK
        rgb[top & (rim < 28)] = SILVER
        rgb[top & (abs(rim - 30) < 0.65)] = AMBER
        # Registration ticks and matching amber datum on the four faces.
        u, w = np.minimum(abs(x), abs(y)), np.maximum(abs(x), abs(y))
        rgb[top & (u < 0.55) & (w < 49) & (w > 32)] = SILVER
        rgb[top & (u < 3) & (w < 35) & (w > 32)] = AMBER
        rgb[abs(z - 6) < 1.5] = INK
        rgb[abs(z - 68) < 0.55] = (110, 132, 147)
        rgb[(abs(x) < 3) & (abs(z - 72) < 4)] = AMBER
        ticks = (abs(z % 5 - 2.5) < 0.28) & (z > 9) & (z < 67)
        rgb[ticks & (abs(x) > 39) & (abs(x) < np.where(z % 10 < 5, 49, 44))] = SILVER
        # Side profile of the stand, from the sole to the socket.
        rgb[(v >= 80) & ~top] = (74, 91, 105)
        rgb[(v >= 80) & (v < 98)] = INK
        rgb[abs(v - 86) < 0.75] = SILVER
        rgb[(abs(x) < 1.5) & (v >= 98) & (v < 130)] = AMBER
        # Bright milled edges sample this swatch, outside the top-view outline.
        rgb[top & (rim < 16)] = SILVER
    grain = rng.normal(0, 2, x.shape) + rng.normal(0, 3, (len(x), 1))
    image = np.clip(rgb + grain[..., None], 0, 255).astype("uint8")
    Image.fromarray(image[::-1]).save(
        MODELS.parent / "textures" / f"insert_peg_{name}.jpg", quality=96, subsampling=0
    )


def finish(stage, name):
    path = f"/{name}/Anodized"
    mat = UsdShade.Material.Define(stage, path)
    types = Sdf.ValueTypeNames
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", types.String).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Color")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", types.Asset).Set(Sdf.AssetPath(f"../textures/insert_peg_{name}.jpg"))
    tex.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
    tex.CreateInput("st", types.Float2).ConnectToSource(reader.CreateOutput("result", types.Float2))
    shader = UsdShade.Shader.Define(stage, path + "/Metal")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", types.Float).Set(0.68 if name == "peg" else 0.48)
    shader.CreateInput("roughness", types.Float).Set(0.34 if name == "peg" else 0.43)
    shader.CreateInput("diffuseColor", types.Color3f).ConnectToSource(
        tex.CreateOutput("rgb", types.Float3)
    )
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", types.Token))
    return mat


def map_faces(mesh, shape, name):
    _, _, width, height, _ = PARTS[name]
    x, y, z = (1000 * shape.triangles).transpose(2, 0, 1)
    normals = shape.face_normals
    nx, ny, nz = normals.T
    u = ny[:, None] * -x + nx[:, None] * y
    v = z + (102 if name == "peg" else 40)
    top = nz > 0.99
    u[top], v[top] = x[top], y[top] + height - width / 2
    if name == "hole":
        bevel = (nz > 0.1) & ~top
        u[bevel], v[bevel] = 0, height - width / 2
        if mesh.GetPrim().GetName() in ("pedestal", "foot"):
            u = np.where(abs(nz[:, None]) > 0.5, y, z)
            v = x + 202
            bevel = abs(nx) > 0.5
            u[bevel], v[bevel] = 0, height - width / 2
    uv = np.column_stack((0.5 + u.ravel() / width, v.ravel() / height))
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set(Vt.Vec2fArray.FromNumpy(uv.astype("f")))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype("f")))
    mesh.SetNormalsInterpolation("uniform")


def build():
    physics = layer()
    table = Sdf.Layer.FindOrOpen(str(MODELS / "stack_blocks_physics.usdc"))
    Sdf.CopySpec(table, "/Table", physics.GetRootLayer(), "/Table")
    physx(physics.GetPrimAtPath("/Table"), "ContactReport", "threshold", 0.0)
    scene = layer()
    world = UsdGeom.Xform.Define(scene, "/World").GetPrim()
    scene.SetDefaultPrim(world)
    for name, parts in (("peg", list(stock())), ("hole", list(jig()))):
        xyz, (yaw, pitch), *_ = PARTS[name]
        body = UsdGeom.Xform.Define(physics, "/" + name)
        obj = UsdGeom.Xform.Define(scene, "/World/Objects/" + name)
        for root in (obj, body):
            root.AddTranslateOp().Set(Gf.Vec3d(*xyz) / 1000)
            orientation = Gf.Rotation(Gf.Vec3d.YAxis(), pitch) * Gf.Rotation(Gf.Vec3d.ZAxis(), yaw)
            root.AddOrientOp().Set(Gf.Quatf(orientation.GetQuat()))
        dynamics(body.GetPrim(), name, [shape for _, shape, _ in parts])
        visual = layer()
        model = UsdGeom.Xform.Define(visual, "/" + name).GetPrim()
        visual.SetDefaultPrim(model)
        texture(name)
        material = finish(visual, name)
        for label, shape, friction in parts:
            collider(add_mesh(body.GetPrim(), label, shape), friction)
            mesh = add_mesh(model, label, shape)
            map_faces(mesh, shape, name)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        visual.GetRootLayer().Export(str(MODELS / f"insert_peg_{name}.usdc"))
    output = Sdf.Layer.CreateAnonymous()
    output.ImportFromString(physics.GetRootLayer().ExportToString())
    output.Export(str(MODELS / "insert_peg_physics.usdc"))
    eye, focus = Gf.Vec3d(0.16, 1.12, 1.17), Gf.Vec3d(-0.14, 0.435, 0.97)
    camera = UsdGeom.Camera.Define(scene, "/World/Detail")
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
    camera.CreateFocalLengthAttr(31)
    camera.CreateHorizontalApertureAttr(24)
    camera.CreateVerticalApertureAttr(15)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, focus, Gf.Vec3d.ZAxis()).GetInverse())
    scene.GetRootLayer().customLayerData = {
        "cameraSettings": {
            "Perspective": {"position": Gf.Vec3d(1.1, 1.7, 1.85), "target": focus},
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
    # Author relative references on the detached layer so their anchor is
    # the installed scene directory, independent of the build directory.
    output = Sdf.Layer.CreateAnonymous()
    output.TransferContent(scene.GetRootLayer())
    output.GetPrimAtPath("/World").referenceList.Prepend(Sdf.Reference("../models/studio.usdc"))
    for name in PARTS:
        spec = output.GetPrimAtPath("/World/Objects/" + name)
        spec.referenceList.Prepend(Sdf.Reference(f"../models/insert_peg_{name}.usdc"))
    scene_path = MODELS.parent / "scenes/insert_peg.usda"
    scene_path.write_text(output.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    build()
