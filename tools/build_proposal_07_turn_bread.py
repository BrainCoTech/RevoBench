"""Build the breakfast setting from shared convex pieces in millimetres."""

import itertools
from pathlib import Path

import numpy as np
from build_precision_weighing import layer, physx
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
M = ROOT / "models"
TASK = "proposal_07_turn_bread"
ORIGIN = np.array([0, 0.60, 0.8225])
STEEL = (0.51, 0.56, 0.59)
CREAM = (0.88, 0.86, 0.78)


def hull(points, color):
    p = np.asarray(points, float)
    h = ConvexHull(p)
    f = h.simplices.copy()
    a, b, c = p[f].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * h.equations[:, :3]).sum(1) < 0
    f[flip] = f[flip, ::-1]
    return p, f, np.tile(color, (len(f), 1))


def strip(a, b, color=STEEL):
    return hull(
        [
            (x, y + dy, z + dz)
            for x, y, z, w, h in (a, b)
            for dy in (-w, w)
            for dz in (-h, h)
        ],
        color,
    )


def utensil(fork):
    color = (0.035, 0.21, 0.21) if fork else (0.54, 0.105, 0.035)
    theta = (np.arange(16) + 0.5) * np.pi / 8

    def ring(x, r):
        return [(x, r * np.cos(t), r * np.sin(t)) for t in theta]

    profile = [(-70, 7), (-67, 10), (59, 10), (63, 8), (66, 6)]
    for a, b in itertools.pairwise(profile):
        yield hull(ring(*a) + ring(*b), color if a[0] < 59 else STEEL)
    neck = [(66, 0, 0, 5, 2), (78, 0, -2, 4, 1.7), (92, 0, -7, 6, 1.3)]
    if fork:
        neck.extend([(105, 0, -8.8, 12, 1), (113, 0, -8.8, 12, 1)])
        for y in (-9.9, -3.3, 3.3, 9.9):
            yield strip((113, y, -8.8, 2.1, 1), (134, y, -8, 1.75, 0.9))
            yield strip((134, y, -8, 1.75, 0.9), (150, y, -5, 1, 0.65))
    else:
        neck.extend(
            [
                (108, 0, -8.6, 34, 1.2),
                (160, 0, -8.6, 34, 1.2),
                (170, 0, -9.35, 32, 0.45),
            ]
        )
    for a, b in itertools.pairwise(neck):
        yield strip(a, b)


def plate():
    theta = np.arange(64) * np.pi / 32

    def point(t, r, z):
        return r * np.cos(t), r * np.sin(t), z

    yield hull([point(t, 80, z) for t in theta for z in (0, 2)], CREAM)
    yield hull([point(t, 102, z) for t in theta for z in (2, 5)], CREAM)
    for t in theta:
        yield hull(
            [
                point(a, r, z)
                for a in (t, t + np.pi / 32)
                for r, z in [(102, 2), (102, 5), (119, 10), (119, 6)]
            ],
            CREAM,
        )


def toast():
    pts = []
    for i in range(4):
        for t in np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 6):
            for z, rad in [(-10, 3), (-7, 7), (7, 7), (10, 3)]:
                pts.append(
                    (
                        (43 if i in (0, 3) else -43) + rad * np.cos(t),
                        (38 if i < 2 else -38) + rad * np.sin(t),
                        z,
                    )
                )
    p, f, c = hull(pts, (0.39, 0.126, 0.032))
    z = p[f, 2].mean(1)
    c[z == 10] = (0.95, 0.69, 0.36)
    c[z == -10] = (0.69, 0.31, 0.084)
    yield p, f, c


def build(physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(
            str(M / "stack_blocks_physics.usdc"), "/Table"
        )
        physx(table, "ContactReport", "threshold", 0.0)
        mat = UsdShade.Material.Define(stage, "/Kitchen")
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(0.95)
        api.CreateDynamicFrictionAttr(0.85)
        api.CreateRestitutionAttr(0.0)
        metal = UsdShade.Material.Define(stage, "/Steel")
        steel = UsdPhysics.MaterialAPI.Apply(metal.GetPrim())
        steel.CreateStaticFrictionAttr(0.30)
        steel.CreateDynamicFrictionAttr(0.25)
        steel.CreateRestitutionAttr(0.0)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    prefix = "" if physical else "/World"
    UsdGeom.Xform.Define(stage, prefix + "/Objects")
    for name, mass, pos, yaw, parts in [
        ("plate", 0.36, (0, 40, 0.25), 0, plate()),
        ("bread", 0.047, (31, 40, 15.55), 0, toast()),
        ("fork", 0.05, (-195, -145, 10.1), -5, utensil(True)),
        ("spatula", 0.072, (195, -145, 10.1), 185, utensil(False)),
    ]:
        path = prefix + "/Objects/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        obj.AddTranslateOp().Set(Gf.Vec3d(*(ORIGIN + np.array(pos) * 0.001)))
        obj.AddOrientOp().Set(
            Gf.Quatf(
                float(np.cos(np.deg2rad(yaw / 2))),
                0,
                0,
                float(np.sin(np.deg2rad(yaw / 2))),
            )
        )
        if physical:
            prim = obj.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
            physx(prim, "RigidBody", "sleepThreshold", 0.0)
            physx(prim, "ContactReport", "threshold", 0.0)
            for j, (p, f, _) in enumerate(parts):
                m = define_mesh(stage, path + f"/part{j}", p * 0.001, f).GetPrim()
                UsdPhysics.CollisionAPI.Apply(m)
                UsdPhysics.MeshCollisionAPI.Apply(m).CreateApproximationAttr(
                    "convexHull"
                )
                physx(m, "Collision", "contactOffset", 0.00025)
                physx(m, "Collision", "restOffset", 0.0)
                UsdShade.MaterialBindingAPI.Apply(m).Bind(
                    metal if name in ("fork", "spatula") and j >= 4 else mat,
                    materialPurpose="physics",
                )
        else:
            p, f, c = zip(*parts)
            offsets = np.cumsum([0] + list(map(len, p)))
            mesh = define_mesh(
                stage,
                path + "/mesh",
                np.vstack(p) * 0.001,
                np.vstack([v + i for v, i in zip(f, offsets)]),
            )
            mesh.CreateDisplayColorPrimvar("uniform").Set(
                Vt.Vec3fArray.FromNumpy(np.vstack(c).astype(np.float32))
            )
            bind_vertex_color_material(
                stage,
                "/World/materials/" + name,
                mesh.GetPrim(),
                0.65 if name == "bread" else 0.32,
            )
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    if physical:
        out.GetPrimAtPath("/Table").referenceList.explicitItems = [
            Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
        ]
    out.Export(str(M / (TASK + ("_physics" if physical else "") + ".usdc")))


def define_mesh(stage, path, points, faces):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32))
    )
    mesh.CreateSubdivisionSchemeAttr("none")
    return mesh


def bind_vertex_color_material(stage, mat_path, mesh_prim, roughness):
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    reader = UsdShade.Shader.Define(stage, f"{mat_path}/vcolor")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    )
    mat.CreateSurfaceOutput().ConnectToSource(
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    )
    UsdShade.MaterialBindingAPI.Apply(mesh_prim).Bind(mat)


def scene():
    path = ROOT / "scenes" / f"{TASK}.usda"
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    for view, eye, look, f in [
        ("Detail", [-0.18, 1.32, 1.56], [0.0, 0.56, 0.87], 30.0),
        ("InHand", [-0.18, 1.32, 1.56], [-0.04, 0.50, 0.96], 25.5),
        ("FlipDetail", [0.0, 0.96, 1.24], [0.0, 0.58, 0.85], 34.0),
        ("Side", [0.56, 0.72, 1.138], [0.0, 0.560, 0.925], 31.0),
        ("Turn", [0.56, 1.22, 1.42], [0.0, 0.605, 0.951], 28.0),
        ("Profile", [0.73, 0.90, 1.28], [0.0, 0.605, 0.946], 26.0),
        ("Overview", [0.46, 1.78, 1.72], [0.0, 0.45, 1.055], 21.0),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + view)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(f)
        cam.CreateHorizontalApertureAttr(24.0)
        cam.CreateVerticalApertureAttr(15.0)
        cam.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {
                "position": Gf.Vec3d(-0.22, 1.38, 1.62),
                "target": Gf.Vec3d(0.0, 0.56, 0.87),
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
    path.write_text(out.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    build(True)
    build(False)
    scene()
