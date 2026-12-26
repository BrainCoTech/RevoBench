"""Build a tabletop brush and matching scoop. Dimensions below are in mm."""

from itertools import product
from pathlib import Path

import numpy as np
from build_precision_weighing import layer, physx
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
M = ROOT / "models"
TASK = "daily_tabletop_sweep_waste_into_dustpan"
ORIGIN = np.array([0.0, 0.60, 0.8225])
TEAL = (0.025, 0.34, 0.32)
OAK = (0.79, 0.42, 0.14)
IVORY = (0.89, 0.87, 0.78)


def box(x, y, z):
    return np.array(list(product(x, y, z)), float)


def handle(root, sign):
    a = (np.arange(24) + 0.5) * np.pi / 12
    return np.vstack(
        [
            np.column_stack((np.full_like(a, root + sign * d), r * np.cos(a), 32 + r * np.sin(a)))
            for d, r in [(0, 10), (126, 10), (129, 9), (131, 6), (132, 2)]
        ]
    )


def parts():
    pan = [
        ("floor", box((-112, -21), (-74, 74), (0, 2)), TEAL),
        (
            "lip",
            np.array(
                [(x, y, z) for x, h in [(-21, 2), (0, 0.08)] for y in [-74, 74] for z in [0, h]]
            ),
            (0.12, 0.5, 0.45),
        ),
        ("back", box((-116, -112), (-74, 74), (0, 43)), TEAL),
        ("handle", handle(-116, -1), OAK),
    ]
    for i, s in enumerate([-1, 1]):
        pan.append(
            (
                f"rail{i}",
                np.array(
                    [
                        (x, y * s, z)
                        for x, h in [(-112, 43), (-55, 36), (-3, 4)]
                        for y in [71, 74]
                        for z in [2, h]
                    ]
                ),
                TEAL,
            )
        )
    yield "dustpan", (0, -85, 0.25), 0.110, pan
    head = [("handle", handle(54, 1), OAK)]
    outline = np.array(
        [
            (x + 5 * np.cos(a), y + 5 * np.sin(a), z)
            for x, y in product([5, 49], [-42, 42])
            for a in np.arange(16) * np.pi / 8
            for z in [27, 42]
        ]
    )
    head.append(("cap", outline, OAK))
    head.append(("bristles", box((0, 54), (-44, 44), (0, 27)), (0.08, 0.24, 0.23)))
    yield "brush", (92, -85, 0.25), 0.080, head
    rng = np.random.default_rng(28)
    for i, (x, y) in enumerate([(43, -31), (53, 0), (37, 31)]):
        v = rng.normal(size=(120, 3))
        v /= np.linalg.norm(v, axis=1)[:, None]
        v *= rng.uniform(0.86, 1.04, (len(v), 1)) * [11.8, 11.5, 10.2]
        v[:, 2] = np.clip(v[:, 2], -7.7, 9.6)
        yield f"waste_{i + 1}", (x, y - 85, 7.95), 0.006, [("paper", v, IVORY)]


def finish(mesh, v, faces, part, color):
    """Facet shading for paper folds and tightly packed rows of nylon."""
    rng = np.random.default_rng(28)
    if part == "bristles":
        # Split each planar side into vertical fibres on the collision envelope.
        vertices = []
        triangles = []
        shades = []
        for a, b in [
            ((0, -44), (54, -44)),
            ((54, -44), (54, 44)),
            ((54, 44), (0, 44)),
            ((0, 44), (0, -44)),
        ]:
            n = int(np.linalg.norm(np.subtract(a, b)) * 4)
            for j, xy in enumerate(np.linspace(a, b, n + 1)):
                k = len(vertices)
                vertices.extend([(*xy, 0), (*xy, 27)])
                if j:
                    triangles.extend([(k - 2, k, k + 1), (k - 2, k + 1, k - 1)])
                    value = (0.55 + 0.5 * abs(np.sin(np.pi * j / 16))) * rng.uniform(0.55, 1.25)
                    shades.extend([np.array(color) * value] * 2)
        for tri in faces:
            if np.ptp(v[tri, 2]) == 0:
                k = len(vertices)
                vertices.extend(v[tri])
                triangles.append((k, k + 1, k + 2))
                shades.append(color)
        mesh.GetPointsAttr().Set((np.array(vertices) * 0.001).astype(np.float32))
        mesh.GetFaceVertexCountsAttr().Set([3] * len(triangles))
        mesh.GetFaceVertexIndicesAttr().Set(np.array(triangles, np.int32).ravel())
    elif part == "paper":
        # Recess the triangular folds without moving any hull vertex.
        # Keep the flattened resting patch intact.
        a, b, c = v[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        center = (a + b + c) / 3
        inset = rng.uniform(0.08, 0.82, (len(faces), 1))
        inset[normal[:, 2] < -0.7] = 0
        vertices = np.vstack((v, center * (1 - inset / 11)))
        k = np.arange(len(faces)) + len(v)
        folded = np.vstack([np.column_stack((faces[:, j - 1], faces[:, j], k)) for j in range(3)])
        mesh.GetPointsAttr().Set((vertices * 0.001).astype(np.float32))
        mesh.GetFaceVertexCountsAttr().Set([3] * len(folded))
        mesh.GetFaceVertexIndicesAttr().Set(folded.astype(np.int32).ravel())
        shades = np.array(color) * rng.uniform(0.63, 1.06, (len(folded), 1))
    elif part in ("cap", "handle"):
        # Subtle longitudinal wood grain on the original triangulated surface.
        import trimesh

        vertices, triangles = v, faces
        for _ in range(3):
            vertices, triangles = trimesh.remesh.subdivide(vertices, triangles)
        x, y, z = vertices.T
        u = y + 0.14 * z + 0.28 * np.sin(x * 0.09 + y * 0.04) + 0.16 * np.cos(z * 0.43 + x * 0.08)
        grain = (
            0.89 + 0.055 * np.sin(u * 3) + 0.045 * np.sin(u * 7 + x * 0.04) + 0.026 * np.cos(u * 11)
        )
        mesh.GetPointsAttr().Set((vertices * 0.001).astype(np.float32))
        mesh.GetFaceVertexCountsAttr().Set([3] * len(triangles))
        mesh.GetFaceVertexIndicesAttr().Set(triangles.astype(np.int32).ravel())
        mesh.CreateDisplayColorPrimvar("vertex").Set((grain[:, None] * color).astype(np.float32))
        return
    else:
        mesh.CreateDisplayColorAttr([color])
        return
    mesh.CreateDisplayColorPrimvar("uniform").Set(np.asarray(shades, np.float32))


def build(physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(M / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        material = UsdShade.Material.Define(stage, "/Surface")
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(0.95)
        api.CreateDynamicFrictionAttr(0.85)
        api.CreateRestitutionAttr(0.0)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    for name, pos, mass, pieces in parts():
        path = ("/" if physical else "/World/Objects/") + name
        body = UsdGeom.Xform.Define(stage, path)
        body.AddTransformOp().Set(
            Gf.Matrix4d().SetTranslate(Gf.Vec3d(*(ORIGIN + np.array(pos) * 0.001)))
        )
        if physical:
            p = body.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(p)
            UsdPhysics.MassAPI.Apply(p).CreateMassAttr(mass)
            physx(p, "RigidBody", "sleepThreshold", 0.0)
            physx(p, "ContactReport", "threshold", 0.0)
        for part, v, color in pieces:
            hull = ConvexHull(v)
            faces = hull.simplices.copy()
            a, b, c = v[faces].transpose(1, 0, 2)
            flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
            faces[flip] = faces[flip, ::-1]
            mesh = UsdGeom.Mesh.Define(stage, path + "/" + part)
            mesh.CreatePointsAttr((v * 0.001).astype(np.float32))
            mesh.CreateFaceVertexCountsAttr([3] * len(faces))
            mesh.CreateFaceVertexIndicesAttr(faces.ravel())
            mesh.CreateSubdivisionSchemeAttr("none")
            p = mesh.GetPrim()
            if physical:
                UsdPhysics.CollisionAPI.Apply(p)
                UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
                physx(p, "Collision", "contactOffset", 0.00025)
                physx(p, "Collision", "restOffset", 0.0)
                UsdShade.MaterialBindingAPI.Apply(p).Bind(material, materialPurpose="physics")
                if name == "dustpan":
                    # Hollow grip and solid moulded scoop.
                    UsdPhysics.MassAPI.Apply(p).CreateDensityAttr(
                        350.0 if part == "handle" else 1050.0
                    )
            else:
                finish(mesh, v, faces, part, color)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    if physical:
        out.GetPrimAtPath("/Table").referenceList.explicitItems = [
            Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
        ]
    path = M / (TASK + ("_physics" if physical else "") + ".usdc")
    # Crate tables may be reordered even when geometry is unchanged.
    existing = Sdf.Layer.FindOrOpen(str(path)) if path.exists() else None
    if existing and existing.ExportToString() == out.ExportToString():
        return
    if not out.Export(str(path)):
        raise OSError(f"Cannot write {path}")


def scene():
    path = ROOT / "scenes" / (TASK + ".usda")
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    for view, eye, look, f in [
        ("Detail", [-0.12, 1.12, 1.50], [-0.005, 0.54, 0.89], 29.0),
        ("PanDetail", [-0.17, 0.83, 1.24], [-0.075, 0.515, 0.88], 27.0),
        ("BrushDetail", [0.10, 0.79, 1.19], [0.135, 0.515, 0.89], 26.0),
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
                "position": Gf.Vec3d(-0.26, 1.18, 1.62),
                "target": Gf.Vec3d(-0.02, 0.54, 0.88),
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
    build(True)
    build(False)
    scene()
