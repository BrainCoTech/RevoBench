"""Shade the original single-mesh Dutch oven without its baked lighting (usd-core 24.5)."""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
MODELS = ROOT / "models"
GRAIN = "oven_brushed_steel.png"
T = Sdf.ValueTypeNames


def material(stage, name, color, metal, roughness):
    path = "/root/Finishes/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", T.Color3f).Set(color)
    shader.CreateInput("metallic", T.Float).Set(metal)
    shader.CreateInput("roughness", T.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat, shader


def brushed_steel(stage, mesh, points, indices):
    mat, shader = material(stage, "Steel", (0.52, 0.56, 0.61), 0.83, 0.46)
    subset = UsdShade.MaterialBindingAPI.Apply(mesh).CreateMaterialBindSubset(
        "Knob", Vt.IntArray.FromNumpy(indices.astype(np.int32))
    )
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat)

    # The machining marks follow the turned cap and run around its stem.
    # Vary roughness only, so neither side carries a painted highlight.
    x, y, z = points.T
    radial = np.hypot(x - 4.5, y)
    uv = np.zeros((len(points), 2), dtype=np.float32)
    mask = z > 192
    uv[mask, 0] = (radial[mask] + 0.45 * (z[mask] - 192)) / 56
    uv[mask, 1] = 0.5 + (x[mask] + y[mask]) / 112
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", T.TexCoord2fArray, "vertex")
    values, lookup = np.unique(uv, axis=0, return_inverse=True)
    st.Set(Vt.Vec2fArray.FromNumpy(values))
    st.SetIndices(Vt.IntArray.FromNumpy(lookup.astype(np.int32).ravel()))
    rng = np.random.default_rng(53)
    grain = rng.normal(119, 20, (1, 192)) + rng.normal(0, 3, (32, 192))
    Image.fromarray(grain.astype(np.uint8)).save(ROOT / "textures" / GRAIN)
    reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", T.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Grain"))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("sourceColorSpace", T.Token).Set("raw")
    tex.CreateInput("file", T.Asset).Set(Sdf.AssetPath("../textures/" + GRAIN))
    tex.CreateInput("st", T.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    shader.GetInput("roughness").ConnectToSource(tex.ConnectableAPI(), "r")


def main():
    # Author a small override layer. PhysX and the MT rays still see exactly
    # the same points, triangles and handle openings as the original scan.
    stage = Usd.Stage.Open(str(MODELS / "dutch_oven.usdc"))
    mesh = next(p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
    transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh))
    vertices = np.asarray(mesh.GetAttribute("points").Get())
    points = (vertices @ transform[:3, :3] + transform[3, :3]) * 3000
    faces = np.asarray(mesh.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
    knob = np.flatnonzero(points[faces, 2].mean(axis=1) > 197.5)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        mat, shader = material(stage, "Enamel", (0.79, 0.698, 0.533), 0.0, 0.32)
        shader.CreateInput("clearcoat", T.Float).Set(0.38)
        shader.CreateInput("clearcoatRoughness", T.Float).Set(0.22)
        UsdShade.MaterialBindingAPI.Apply(mesh).Bind(mat)
        brushed_steel(stage, mesh, points, knob)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetSessionLayer())
    out.defaultPrim = "root"
    root = out.GetPrimAtPath("/root")
    root.specifier = Sdf.SpecifierDef
    root.referenceList.prependedItems = [Sdf.Reference("./dutch_oven.usdc")]
    out.Export(str(MODELS / "carry_dutch_oven.usdc"))


if __name__ == "__main__":
    main()
