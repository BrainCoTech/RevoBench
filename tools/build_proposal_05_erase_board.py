"""Build the #29 mini-chalkboard and whiteboard-eraser assets using usd-core.

Run from any directory. Uses the Public studio, stack_blocks table and RevoTron.
"""

import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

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


def build_visuals(assets):
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    UsdGeom.Scope.Define(stage, "/World/materials")
    UsdGeom.Xform.Define(stage, "/World/Objects")

    for name, spec in SPECS.items():
        pts, faces, uv, tex_path = assets[name]
        mat_path = f"/World/materials/{name}"
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/PBRShader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(spec["roughness"])
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)

        reader = UsdShade.Shader.Define(stage, f"{mat_path}/stReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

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

        world_xyz = ORIGIN + np.array(spec["pose_rel_table"], dtype=np.float64)
        obj = UsdGeom.Xform.Define(stage, f"/World/Objects/{name}")
        obj.AddTranslateOp().Set(Gf.Vec3d(*world_xyz.tolist()))
        obj.AddOrientOp().Set(Gf.Quatf(1.0))
        mesh = populate_mesh(stage, f"/World/Objects/{name}/mesh", pts, faces, uv=uv)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    stage.GetRootLayer().Export(str(M / f"{TASK}.usdc"))


def build_scene():
    path = ROOT / "scenes" / f"{TASK}.usda"
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    # Views from the robot side of the upright slate.
    for view, eye, look, f in [
        ("Detail", [-0.58, 0.24, 1.24], [0.01, 0.62, 0.96], 29.0),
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
                "position": Gf.Vec3d(-0.28, 0.14, 1.56),
                "target": Gf.Vec3d(0.01, 0.604, 0.918),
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
