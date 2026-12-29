"""Build the mini-chalkboard and whiteboard-eraser assets using usd-core.

Run from any directory. Uses the Public studio, stack_blocks table and RevoTron.
"""

import hashlib
from itertools import pairwise
from pathlib import Path

import numpy as np
import trimesh
from build_common import layer, physx
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from revobench.tabletop.verify_erase import (
    CELL_MM,
    CENTER,
    CENTER_Z,
    INWARD,
    SIZE,
    SLATE_MM,
)

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "src/revobench"
M = ROOT / "models"
SRC = M / "erase_board_source"
TASK = "proposal_05_erase_board"
ORIGIN = np.array([0.0, 0.60, 0.8225])

# Bench2Dex/Assets revision bf65215f844d1fca30750e4cc70d7266650abf0a.
# Masses match upstream config.yaml and real physical tabletop objects:
#   - 22.5 x 30 cm tabletop wooden easel mini-chalkboard: 350 g (200-500 g range)
#   - 11.0 x 5.7 x 4.1 cm felt/plastic whiteboard eraser: 60 g (30-80 g range)
SPECS = {
    "chalkboard": {
        "rel_path": "219_mini-chalkboard/base0.glb",
        "sha256": "3ed48d4da7a559813502ec78d1e798cdf291cd671615ab7b02baa556eb38947a",
        "rotation_deg": (90.0, 0.0, 0.0),
        "scale": 0.157746704884854,
        "pose_rel_table": (0.0, 0.15, 0.0004),
        "mass_kg": 0.35,
        "static_friction": 0.50,
        "dynamic_friction": 0.40,
        "restitution": 0.0,
        "roughness": 0.75,
        "vhacd": (64, 64, 1000000, 0.5),
    },
    "eraser": {
        "rel_path": "217_whiteboard-eraser/base0.glb",
        "sha256": "e833d4f786fa24dda67011dbfc4ef31e223376f8955733db25393bb2542119d9",
        "rotation_deg": (90.0, 0.0, 0.0),
        "scale": 0.0578740238644995,
        "pose_rel_table": (0.04, -0.16, 0.0004),
        "mass_kg": 0.06,
        "static_friction": 0.65,
        "dynamic_friction": 0.55,
        "restitution": 0.0,
        "roughness": 0.65,
        # Preserve the raised working surface. The coarser single hull loses
        # over a millimetre of the black felt at the apex.
        "vhacd": (64, 64, 4000000, 0.02),
    },
}


def load_verified(name):
    spec = SPECS[name]
    path = SRC / spec["rel_path"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"Unexpected upstream hash for {name}: {digest}")
    scene = trimesh.load(str(path))
    mesh = scene.to_geometry() if isinstance(scene, trimesh.Scene) else scene
    rot = Rotation.from_euler("xyz", spec["rotation_deg"], degrees=True).as_matrix()
    pts = np.asarray(mesh.vertices, dtype=np.float64) @ rot.T * spec["scale"]
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    offset = np.array([-(mn[0] + mx[0]) / 2.0, -(mn[1] + mx[1]) / 2.0, -mn[2]])
    pts = (pts + offset).astype(np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    uv = np.asarray(mesh.visual.uv, dtype=np.float32)
    tex = mesh.visual.material.baseColorTexture
    tex_path = SRC / f"{name}_basecolor.png"
    tex.convert("RGB").save(tex_path, optimize=True)
    return pts, faces, uv, tex_path


def populate_mesh(stage, path, pts, faces, uv=None):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 3))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mn, mx = pts.min(axis=0).tolist(), pts.max(axis=0).tolist()
    mesh.CreateExtentAttr([Gf.Vec3f(*mn), Gf.Vec3f(*mx)])
    if uv is not None:
        primvars = UsdGeom.PrimvarsAPI(mesh.GetPrim())
        st = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(uv))
    return mesh


def build_physics(assets):
    stage = layer()
    table = stage.DefinePrim("/Table")
    table.GetReferences().AddReference(str(M / "stack_blocks_physics.usdc"), "/Table")
    physx(table, "ContactReport", "threshold", 0.0)
    UsdGeom.Scope.Define(stage, "/Materials")

    for name, spec in SPECS.items():
        pts, faces, _, _ = assets[name]
        mat_prim = UsdShade.Material.Define(stage, f"/Materials/{name}").GetPrim()
        pmat = UsdPhysics.MaterialAPI.Apply(mat_prim)
        pmat.CreateStaticFrictionAttr(spec["static_friction"])
        pmat.CreateDynamicFrictionAttr(spec["dynamic_friction"])
        pmat.CreateRestitutionAttr(spec["restitution"])

        world_xyz = ORIGIN + np.array(spec["pose_rel_table"], dtype=np.float64)
        body = UsdGeom.Xform.Define(stage, f"/{name}")
        body.AddTranslateOp().Set(Gf.Vec3d(*world_xyz.tolist()))
        body.AddOrientOp().Set(Gf.Quatf(1.0))
        bp = body.GetPrim()
        rb = UsdPhysics.RigidBodyAPI.Apply(bp)
        rb.CreateRigidBodyEnabledAttr(True)
        rb.CreateKinematicEnabledAttr(False)
        UsdPhysics.MassAPI.Apply(bp).CreateMassAttr(spec["mass_kg"])
        physx(bp, "RigidBody", "sleepThreshold", 0.0)
        bp.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False).Set(
            False
        )
        physx(bp, "ContactReport", "threshold", 0.0)

        col = populate_mesh(stage, f"/{name}/mesh", pts, faces)
        cp = col.GetPrim()
        UsdPhysics.CollisionAPI.Apply(cp).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(cp).CreateApproximationAttr("convexDecomposition")
        # Public standard clearances; never alter contactOffset/restOffset.
        physx(cp, "Collision", "contactOffset", 0.00025)
        physx(cp, "Collision", "restOffset", 0.0)
        max_hulls, hull_verts, voxel_res, err_pct = spec["vhacd"]
        cp.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
        cp.CreateAttribute(
            "physxConvexDecompositionCollision:maxConvexHulls", Sdf.ValueTypeNames.Int, False
        ).Set(max_hulls)
        cp.CreateAttribute(
            "physxConvexDecompositionCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, False
        ).Set(hull_verts)
        cp.CreateAttribute(
            "physxConvexDecompositionCollision:voxelResolution", Sdf.ValueTypeNames.Int, False
        ).Set(voxel_res)
        cp.CreateAttribute(
            "physxConvexDecompositionCollision:errorPercentage", Sdf.ValueTypeNames.Float, False
        ).Set(err_pct)
        cp.CreateAttribute(
            "physxConvexDecompositionCollision:shrinkWrap", Sdf.ValueTypeNames.Bool, False
        ).Set(True)
        UsdShade.MaterialBindingAPI.Apply(cp).Bind(
            UsdShade.Material.Get(stage, f"/Materials/{name}"), materialPurpose="physics"
        )

    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    spec_t = out.GetPrimAtPath("/Table")
    spec_t.referenceList.explicitItems = [Sdf.Reference("./stack_blocks_physics.usdc", "/Table")]
    out.Export(str(M / f"{TASK}_physics.usdc"))


def paint_slate():
    """Hand lettering in board millimetres. One output texel per contact cell."""
    rng = np.random.default_rng(45)
    # Reuse the scanned slate's mottling, with fine chalk dust in the grain.
    with Image.open(SRC / "chalkboard_basecolor.png") as image:
        crop = image.crop((1070, 645, 1620, 1195)).resize((SIZE, SIZE))
    grain = rng.normal(0, 2, (SIZE, SIZE, 1))
    bare = (np.asarray(crop) + grain + [-16, 0, -3]).clip(0, 255).astype("uint8")
    Image.fromarray(bare).save(SRC / "slate_clean.png")

    scale = 4
    art = Image.new("RGBA", (SIZE * scale, SIZE * scale))
    pen = ImageDraw.Draw(art)
    white, blue, gold = "#fffef0", "#99e7ff", "#ffdc79"

    def stroke(points, color=white, width=3.0):
        xy = np.array(points).reshape(-1, 2) - [0, CENTER_Z]
        xy = (SLATE_MM / 2 + xy * [1, -1]) * (scale / CELL_MM)
        # Vary pressure and edges along each stroke, including round lift-offs.
        for a, b in pairwise(xy):
            n = max(2, int(np.linalg.norm(a - b) / 6))
            path = np.linspace(a, b, n) + rng.normal(0, 1.3, (n, 2))
            r = width * scale / CELL_MM * rng.uniform(0.44, 0.55)
            pen.line(list(map(tuple, path)), fill=color, width=round(2 * r), joint="curve")
            for x, y in (a, b):
                pen.ellipse((x - r, y - r, x + r, y + r), fill=color)

    # Locked header with a double rule, separate from the exercise.
    stroke([-70, 212, -28, 213, 30, 212, 70, 213], gold, 1.7)
    stroke([-70, 215, -41, 215], gold, 1.0)
    stroke([-52, 219, -52, 229, -38, 229, -38, 219, -52, 219], gold, 2.1)
    stroke([-50, 229, -50, 234, -48, 237, -44, 238, -41, 236, -40, 230], gold, 2.2)
    stroke([-45, 225, -45, 223], gold, 2.5)
    stroke([-27, 220, -26, 236, -19, 225, -12, 237, -12, 220], gold, 2.4)
    stroke([-6, 220, 1, 237, 7, 220], gold, 2.5)
    stroke([-4, 225, 5, 226], gold, 2.0)
    stroke([13, 236, 29, 237], gold, 2.5)
    stroke([21, 236, 20, 220], gold, 2.6)
    stroke([36, 236, 35, 220], gold, 2.4)
    stroke([48, 237, 47, 220], gold, 2.6)
    stroke([36, 228, 47, 229], gold, 2.3)

    # fmt: off
    def squared(x, z):
        stroke([x, z+9, x+3, z+12, x+7, z+12, x+9, z+10, x+8, z+7,
                x, z, x+10, z+1], blue, 2.4)

    # a² + b² = c², with a right-angle sketch beside the second line.
    stroke([-28, 173, -31, 177, -36, 177, -41, 172, -43, 165, -41, 161,
            -37, 160, -33, 163, -28, 172])
    stroke([-27, 178, -29, 163, -26, 160])
    squared(-21, 175)
    stroke([-5, 169, 10, 170])
    stroke([3, 177, 2, 162])
    stroke([21, 187, 18, 161, 21, 170, 27, 176, 32, 175, 34, 172, 33, 166,
            28, 161, 22, 160, 18, 162])
    squared(39, 175)
    stroke([-44, 141, -28, 142])
    stroke([-44, 133, -28, 134])
    stroke([-3, 143, -7, 146, -13, 145, -18, 139, -18, 132, -14, 129,
            -9, 129, -3, 133])
    squared(2, 140)
    stroke([-19, 122, 10, 124], blue, 1.8)
    stroke([22, 127, 23, 149, 49, 127, 22, 127], blue, 2.2)
    stroke([22, 133, 28, 133, 28, 127], blue, 1.5)
    # fmt: on

    marks = np.asarray(art.resize((SIZE, SIZE), Image.Resampling.BOX))
    alpha = marks[:, :, 3:] / 255 * rng.uniform(0.72, 1, (SIZE, SIZE, 1))
    written = bare * (1 - alpha) + marks[:, :, :3] * alpha
    path = SRC / "slate_chalk.png"
    Image.fromarray(written.astype("uint8")).save(path)
    return path


def material(stage, name, tex_path, roughness, uv_name="st"):
    mat_path = f"/World/materials/{name}"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PBRShader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)

    reader = UsdShade.Shader.Define(stage, f"{mat_path}/stReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(uv_name)

    tex = UsdShade.Shader.Define(stage, f"{mat_path}/diffuseTexture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./erase_board_source/" + tex_path.name)
    )
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def build_visuals(assets):
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    UsdGeom.Scope.Define(stage, "/World/materials")
    UsdGeom.Xform.Define(stage, "/World/Objects")

    for name, spec in SPECS.items():
        pts, faces, uv, tex_path = assets[name]
        mat = material(stage, name, tex_path, spec["roughness"])
        world_xyz = ORIGIN + np.array(spec["pose_rel_table"], dtype=np.float64)
        obj = UsdGeom.Xform.Define(stage, f"/World/Objects/{name}")
        obj.AddTranslateOp().Set(Gf.Vec3d(*world_xyz.tolist()))
        obj.AddOrientOp().Set(Gf.Quatf(1.0))
        mesh = populate_mesh(stage, f"/World/Objects/{name}/mesh", pts, faces, uv=uv)
        binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        binding.Bind(mat)
        if name == "chalkboard":
            # Rebind just the front slate triangles. Keep all original points,
            # topology, wood UVs and the entire collision layer unchanged.
            mm = pts * 1000
            on_plane = abs((mm - CENTER) @ INWARD) < 0.05
            ids = np.flatnonzero(on_plane[faces].all(axis=1)).astype("int32")
            face = binding.CreateMaterialBindSubset("writing", Vt.IntArray.FromNumpy(ids))
            coords = (mm[:, [0, 2]] - [0, CENTER_Z]) / SLATE_MM + 0.5
            uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "slate", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            )
            uv.Set(Vt.Vec2fArray.FromNumpy(coords.astype("float32")))
            ink = material(stage, "slate", paint_slate(), spec["roughness"], "slate")
            UsdShade.MaterialBindingAPI.Apply(face.GetPrim()).Bind(ink)

    stage.GetRootLayer().Export(str(M / f"{TASK}.usdc"))


def build_scene():
    path = ROOT / "scenes" / f"{TASK}.usda"
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    # Views from the robot side of the upright slate.
    for view, eye, look, f in [
        ("Detail", [-0.58, 0.24, 1.24], [0.01, 0.62, 0.96], 29.0),
        ("Chalk", [-0.123, 0.381, 0.950], [0.0, 0.735, 0.985], 23.0),
        ("Trail", [-0.285, 0.41, 1.07], [0.0, 0.735, 0.985], 28.0),
        ("Overview", [-1.18, 1.05, 1.72], [0.0, 0.39, 1.06], 20.0),
        ("Profile", [-0.99, 0.63, 1.16], [0.0, 0.53, 1.00], 27.0),
        ("Front", [-0.28, 0.14, 1.56], [0.01, 0.604, 0.918], 25.0),
        ("Wipe", [-0.46, 0.35, 1.128], [0.0, 0.706, 1.006], 30.0),
        ("Oblique", [-0.535, 0.545, 1.17], [0.0, 0.694, 0.995], 31.0),
        ("Turn", [-0.347, 0.626, 1.072], [0.034, 0.427, 0.941], 21.0),
        ("Grip", [-0.338, 0.236, 1.017], [0.034, 0.421, 0.945], 19.0),
        ("Across", [0.394, 0.51, 1.217], [0.0, 0.697, 0.99], 22.0),
        ("Sweep", [0.035, 0.346, 1.26], [0.0, 0.7, 0.99], 21.0),
        ("Carry", [-0.391, 0.401, 1.047], [0.015, 0.565, 0.978], 16.0),
        ("Felt", [-0.34, 0.642, 1.105], [0.0, 0.705, 0.984], 27.0),
        ("Board", [0.18, 0.28, 1.11], [0.0, 0.75, 0.973], 28.0),
        ("Pad", [-0.16, 0.23, 1.027], [0.04, 0.44, 0.84], 39.0),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + view)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(f)
        cam.CreateHorizontalApertureAttr(24.0)
        cam.CreateVerticalApertureAttr(15.0)
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {
                "position": Gf.Vec3d(-0.54, 0.18, 1.15),
                "target": Gf.Vec3d(0.01, 0.62, 0.96),
            },
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(root)
    out.GetPrimAtPath("/World").referenceList.explicitItems = [
        Sdf.Reference("../models/studio.usdc"),
        Sdf.Reference("../models/" + TASK + ".usdc"),
    ]
    path.write_text(out.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    assets = {name: load_verified(name) for name in SPECS}
    build_physics(assets)
    build_visuals(assets)
    build_scene()
    print("BUILT", TASK)
