"""Prepare the five SimReady fruit and Poly Haven basket from their pinned sources."""

import shutil
import sys
from pathlib import Path

import numpy as np
from build_bun_weighing import object_pair
from build_precision_weighing import MODELS, box, collision, layer
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

# Source, reset XY in mm, mass (kg). Do not rescale the source fruit.
FRUIT = {
    "apple": ("apple_d01", 301, 495, 0.101),
    "lemon": ("lemon_a01", -302, 419, 0.094),
    "lime": ("lime_a02", 327, 343, 0.081),
    "tangerine": ("tangerine_d01", -306, 577, 0.079),
    "pear": ("pear_b01", 310, 648, 0.116),
}
TABLE = 822.5
TEXTURES = MODELS.parent / "textures"


def textured(parent, src, points, texture):
    stage = parent.GetStage()
    mesh = UsdGeom.Mesh.Define(stage, parent.GetPath().AppendChild("skin"))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(src.GetFaceVertexCountsAttr().Get())
    mesh.CreateFaceVertexIndicesAttr(src.GetFaceVertexIndicesAttr().Get())
    mesh.CreateSubdivisionSchemeAttr("none")
    st = UsdGeom.PrimvarsAPI(src).GetPrimvar("st")
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray)
    uv.SetInterpolation(st.GetInterpolation())
    uv.Set(st.ComputeFlattened())
    mat = UsdShade.Material.Define(stage, parent.GetPath().AppendChild("finish"))
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.52)
    reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("uv"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    tex = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("color"))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("../textures/" + texture))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )
    mat.CreateSurfaceOutput().ConnectToSource(
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh


def convex(parent, name, points):
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
    faces[flip] = faces[flip, ::-1]
    vertices, ids = np.unique(faces.ravel(), return_inverse=True)
    mesh = UsdGeom.Mesh.Define(parent.GetStage(), parent.GetPath().AppendChild(name))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points[vertices].astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(ids.tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    collision(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")


def mesh_of(stage):
    (mesh,) = (UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
    return mesh, np.array(mesh.GetPointsAttr().Get(), dtype=float)


def basket(view, sim, folder):
    stage = Usd.Stage.Open(str(folder / "wicker_basket_01_1k.usdc"))
    src, points = mesh_of(stage)
    visual, body = object_pair(view, sim, "basket", "/basket", (0, 497, TABLE + 1.05), 0.35)
    texture = "wicker_basket_01_diff_1k.jpg"
    shutil.copyfile(folder / "textures" / texture, TEXTURES / texture)
    mesh = textured(visual, src, points, texture)
    if src.GetNormalsAttr().Get():
        mesh.CreateNormalsAttr(src.GetNormalsAttr().Get())
        mesh.SetNormalsInterpolation(src.GetNormalsInterpolation())
    # Closed floor and four sloping walls follow the measured inner section.
    box(body, "floor", (0, 0, 5.5), (334, 254, 13), None)
    for i in range(2):
        for sign in (-1, 1):
            corners = []
            for z, half in [(-1, [154, 116]), (116, [173, 132])]:
                for face in (0, 15):
                    for side in (-1, 1):
                        xy = [sign * (half[i] + face), side * (half[1 - i] + 14)]
                        corners.append([*xy[:: 1 - 2 * i], z])
            convex(body, f"wall_{i}_{int(sign > 0)}", np.array(corners) * 0.001)


def produce(view, sim, folder):
    for name, (kind, x, y, mass) in FRUIT.items():
        source = folder / ("food_produce_" + kind) / "simready_usd"
        stage = Usd.Stage.Open(str(source / "payloads/geometries.usd"))
        src, points = mesh_of(stage)
        rotation = np.eye(3)
        if name == "pear":
            # Lay the long axis across the hand, with the stem pointing out.
            rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        points = points @ rotation.T
        points -= (points.max(0) + points.min(0)) / 2
        visual, body = object_pair(
            view, sim, name, "/" + name, (x, y, TABLE - points[:, 2].min() * 1000 + 0.12), mass
        )
        texture = "fruit_" + name + ".jpg"
        with Image.open(next((source / "Textures").glob("*_alb.png"))) as im:
            im.thumbnail((768, 768), Image.Resampling.LANCZOS)
            im.convert("RGB").save(TEXTURES / texture, quality=94, subsampling=0)
        mesh = textured(visual, src, points, texture)
        normals = np.asarray(src.GetNormalsAttr().Get()) @ rotation.T
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
        mesh.SetNormalsInterpolation(src.GetNormalsInterpolation())
        convex(body, "hull", points)


def main(folder):
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    mat = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    mat.CreateStaticFrictionAttr(1.0)
    mat.CreateDynamicFrictionAttr(0.85)
    mat.CreateRestitutionAttr(0.04)
    produce(view, sim, folder)
    basket(view, sim, folder / "wicker_basket_01")
    view.GetRootLayer().Export(str(MODELS / "fruit_basket.usdc"))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [Sdf.Reference("./stack_blocks_physics.usdc", "/Table")]
    out.Export(str(MODELS / "fruit_basket_physics.usdc"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
