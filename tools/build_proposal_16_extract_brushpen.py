"""Convert 155_book/base1.glb and turn a bamboo brush on a common metric lathe.

Run with the original book GLB as the sole argument. Both USD layers use
the same vertices and faces. Each brush section is individually convex.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
MODELS = ROOT / "models"
TASK = "proposal_16_extract_brushpen"
ORIGIN = np.array([0, 0.60, 0.8225])
PEN = np.array([45, -155, 9.10])
BOOK = np.array([232, 155, 23])
# The fore-edge corner crosses the shaft, leaving the butt outside the cover.
BOOK_R = Rotation.from_euler("zx", [-35, -4.22], degrees=True)
BOOK_POS = PEN * [1, 1, 0] + [-78, -16, 0.25] - BOOK_R.apply(BOOK * [0.5, -0.5, -0.5])
BOOK_POS[2] += -BOOK_R.apply([-BOOK[0], BOOK[1], 0])[2]
EBONY = (0.022, 0.009, 0.007)
GOLD = (0.81, 0.45, 0.13)
RED = (0.48, 0.033, 0.009)
HORN = (0.017, 0.014, 0.012)


def hardcover(source):
    # Keep the original atlas without transcoding and the author's UV seams.
    glb = source.read_bytes()
    size = struct.unpack_from("<I", glb, 12)[0]
    doc = json.loads(glb[20 : 20 + size])
    image = next(i for i in doc["images"] if i["name"] == "texture_diffuse")
    view = doc["bufferViews"][image["bufferView"]]
    start = 28 + size + view.get("byteOffset", 0)
    texture = ROOT / "textures" / f"{TASK}_cover.png"
    texture.write_bytes(glb[start : start + view["byteLength"]])
    (mesh,) = trimesh.load(source, force="scene", process=False).dump()
    p = mesh.vertices[:, [0, 2, 1]] * [1, -1, 1]
    p = ((p - p.min(0)) / np.ptp(p, axis=0) - 0.5) * BOOK
    return [("hardcover", p, mesh.faces, mesh.visual.uv, texture.name)]


def fibres():
    """Unwrap the bamboo and the tuft along X. Grain follows the shaft."""
    rng = np.random.default_rng(31)
    for key, start, stop, width in [("bamboo", -106, 54, 1536), ("hair", 81, 119, 512)]:
        x = np.linspace(start, stop, width)[None, :]
        a = np.linspace(0, 2 * np.pi, 512)[:, None]
        strands = rng.normal(size=(512, 1))
        if key == "bamboo":
            grain = 0.94 + 0.05 * np.sin(8 * a + x / 45) + 0.05 * strands
            grain += 0.04 * np.sin(45 * a + x / 22) + 0.024 * np.sin(106 * a + x / 7)
            for node in (-68, 24):
                d = x - node - 0.5 * np.cos(3 * a) - 0.25 * np.sin(8 * a)
                grain -= 0.22 * np.exp(-((d / 2.6) ** 2)) + 0.29 * np.exp(
                    -((d / 0.37) ** 2)
                )
                grain += 0.17 * np.exp(-(((d - 0.85) / 0.42) ** 2))
            rgb = grain[:, :, None] * [225, 163, 79]
        else:
            ink = np.clip((x - 98 + 1.5 * strands) / 16, 0, 1)
            tint = 1 - ink * ink * (3 - 2 * ink)
            grain = 0.94 + 0.1 * strands + 0.07 * np.sin(57 * a + x / 9)
            rgb = grain[:, :, None] * (
                tint[:, :, None] * [203, 190, 159] + [40, 37, 33]
            )
        texture = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
        texture.save(ROOT / "textures" / f"{TASK}_{key}.png")


def brush():
    # Profiles in mm, measured from the shaft origin towards the writing end.
    # Duplicate the seam for shading. The two end caps close each convex solid.
    segments = [
        ("finial", [(-119, 2.8), (-118, 4.8), (-115, 7.5)], EBONY),
        ("butt", [(-115, 7.5), (-108, 9)], EBONY),
        ("inlay", [(-108, 9), (-106, 9)], GOLD),
        ("tail", [(-106, 9), (-78, 9)], "bamboo"),
        ("shaft", [(-78, 9), (-53, 9)], "bamboo"),
        ("barrel", [(-53, 9), (54, 9)], "bamboo"),
        ("binding", [(54, 9), (56, 9)], GOLD),
        ("lacquer", [(56, 9), (60, 9)], RED),
        ("collar", [(60, 9), (61, 9)], GOLD),
        ("ferrule", [(61, 9), (72, 9), (76, 8.3)], HORN),
        ("rim", [(76, 8.3), (77.5, 8.3)], GOLD),
        ("socket", [(77.5, 8.3), (80, 8.2), (81, 7.4)], HORN),
        ("hairs", [(81, 7.0), (87, 7.15), (95, 6.35), (102, 5.0)], "hair"),
        ("point", [(102, 5.0), (110, 3), (117, 0.65), (119, 0.12)], "hair"),
    ]
    n = 32
    angle = (np.arange(n + 1) + 0.5) * (2 * np.pi / n)
    for name, profile, finish in segments:
        points = []
        faces = []
        uv = []
        for k, (x, radius) in enumerate(profile):
            for j, a in enumerate(angle):
                points.append((x, radius * np.cos(a), radius * np.sin(a)))
                u = (x + 106) / 160 if finish == "bamboo" else (x - 81) / 38
                uv.append((u, j / n))
                if k and j:
                    b = len(points) - 1
                    a0 = b - n - 2
                    faces.extend([(a0, a0 + 1, b), (a0, b, b - 1)])
        end = (len(profile) - 1) * (n + 1)
        for j in range(1, n - 1):
            faces.extend([(0, j + 1, j), (end, end + j, end + j + 1)])
        yield name, np.array(points), np.array(faces), np.array(uv), finish


def surface(stage, mesh, data, finish):
    name = mesh.GetPrim().GetName()
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    types = Sdf.ValueTypeNames
    cover = name == "hardcover"
    if not cover:
        # Smooth the radial shading while preserving hard edges at the caps.
        vertices = np.array(mesh.GetPointsAttr().Get())
        normals = vertices.copy()
        normals[:, 0] = 0
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        flat = np.ptp(vertices[ids, 0], axis=1) == 0
        normals = normals[ids]
        normals[flat] = np.array([1, 0, 0])
        normals[flat & (vertices[ids[:, 0], 0] == vertices[:, 0].min())] *= -1
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3)))
        mesh.SetNormalsInterpolation("faceVarying")
    diffuse = shader.CreateInput("diffuseColor", types.Color3f)
    if isinstance(finish, str):
        reader = UsdShade.Shader.Define(stage, path + "/read")
        file = finish if cover else f"{TASK}_{finish}.png"
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", types.TexCoord2fArray, "vertex"
        ).Set(Vt.Vec2fArray.FromNumpy(data.astype(np.float32)))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", types.String).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/atlas")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", types.Asset).Set(Sdf.AssetPath("../textures/" + file))
        tex.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
        tex.CreateInput("st", types.Float2).ConnectToSource(
            reader.CreateOutput("result", types.Float2)
        )
        tex.CreateInput("wrapS", types.Token).Set("clamp")
        tex.CreateInput("wrapT", types.Token).Set("repeat")
        diffuse.ConnectToSource(tex.CreateOutput("rgb", types.Float3))
    else:
        diffuse.Set(Gf.Vec3f(*finish))
    roughness = 0.65 if cover or finish == "hair" else 0.30
    shader.CreateInput("roughness", types.Float).Set(roughness)
    shader.CreateInput("metallic", types.Float).Set(0.78 if finish == GOLD else 0.0)
    mat.CreateSurfaceOutput().ConnectToSource(
        shader.CreateOutput("surface", types.Token)
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def build(physical, book):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(
            str(MODELS / "stack_blocks_physics.usdc"), "/Table"
        )
        physx(table, "ContactReport", "threshold", 0.0)
        materials = []
        for name, mu, sliding in (("Polished", 0.25, 0.20), ("Bamboo", 0.95, 0.85)):
            mat = UsdShade.Material.Define(stage, "/" + name)
            api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            api.CreateStaticFrictionAttr(mu)
            api.CreateDynamicFrictionAttr(sliding)
            api.CreateRestitutionAttr(0.0)
            materials.append(mat)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    prefix = "" if physical else "/World"
    UsdGeom.Xform.Define(stage, prefix + "/Objects")
    for name, mass, pos, rotation, parts in [
        ("book", 0.385, BOOK_POS, BOOK_R, book),
        ("brushpen", 0.043, PEN, Rotation.identity(), brush()),
    ]:
        path = prefix + "/Objects/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        obj.AddTranslateOp().Set(Gf.Vec3d(*(ORIGIN + pos * 0.001)))
        x, y, z, w = rotation.as_quat()
        obj.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
        if physical:
            prim = obj.GetPrim()
            body = UsdPhysics.RigidBodyAPI.Apply(prim)
            body.CreateRigidBodyEnabledAttr(True)
            body.CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
            prim.CreateAttribute(
                "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False
            ).Set(False)
            physx(prim, "RigidBody", "sleepThreshold", 0.0)
            physx(prim, "ContactReport", "threshold", 0.0)
        for part, points, faces, data, finish in parts:
            mesh = UsdGeom.Mesh.Define(stage, path + "/" + part)
            mesh.CreatePointsAttr(
                Vt.Vec3fArray.FromNumpy((points * 0.001).astype(np.float32))
            )
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
            mesh.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32))
            )
            mesh.CreateSubdivisionSchemeAttr("none")
            if physical:
                prim = mesh.GetPrim()
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
                    "convexHull"
                )
                physx(prim, "Collision", "contactOffset", 0.00025)
                physx(prim, "Collision", "restOffset", 0.0)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    materials[int(part == "barrel")], materialPurpose="physics"
                )
            else:
                surface(stage, mesh, data, finish)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    if physical:
        out.GetPrimAtPath("/Table").referenceList.explicitItems = [
            Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
        ]
    out.Export(str(MODELS / (TASK + ("_physics" if physical else "") + ".usdc")))


def scene():
    stage = layer()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    for view, eye, look, focal in [
        ("Overview", [0.36, 1.77, 1.68], [0.0, 0.36, 1.078], 21),
        ("Profile", [0.93, 0.80, 1.07], [0.0, 0.42, 0.95], 23),
        ("Detail", [0.19, 1.15, 1.50], [0.03, 0.48, 0.90], 32),
        ("Grip", [0.13, 0.85, 1.045], [0.076, 0.456, 0.88], 30),
        ("Corner", [-0.25, 0.17, 0.935], [-0.01, 0.46, 0.85], 37),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + view)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        cam.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {
                "position": Gf.Vec3d(0.19, 1.15, 1.50),
                "target": Gf.Vec3d(0.03, 0.48, 0.90),
            },
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(root)
    out.GetPrimAtPath("/World").referenceList.explicitItems = [
        Sdf.Reference("../models/studio.usdc"),
        Sdf.Reference(f"../models/{TASK}.usdc"),
    ]
    path = ROOT / "scenes" / f"{TASK}.usda"
    path.write_text(out.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    fibres()
    data = hardcover(parser.parse_args().book)
    build(True, data)
    build(False, data)
    scene()
