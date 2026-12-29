"""Build the tea service and its standalone physics layer (dimensions in mm)."""

from math import cos, pi, sin

import numpy as np
from build_bun_weighing import hull, object_pair, slab, surface
from build_marker_capping import CREAM, TABLE, body, solid
from build_common import MODELS, box, collision, layer, physx, rigid, xform
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

OAK = (0.56, 0.265, 0.086)
EDGE = (0.215, 0.071, 0.021)
JADE = (0.033, 0.23, 0.166)
BRASS = (0.88, 0.49, 0.132)


def table(sim):
    studio = Usd.Stage.Open(str(MODELS / "studio.usdc"))
    source = studio.GetPrimAtPath("/World/Table")
    top = UsdGeom.Xform.Define(sim, "/Table")
    top.AddTranslateOp().Set(source.GetAttribute("xformOp:translate").Get())
    top.AddOrientOp().Set(source.GetAttribute("xformOp:orient").Get())
    model = source.GetChild("Model")
    top.AddScaleOp().Set(model.GetAttribute("xformOp:scale").Get())
    UsdPhysics.RigidBodyAPI.Apply(top.GetPrim()).CreateKinematicEnabledAttr(True)
    material = UsdShade.Material.Define(sim, "/Table/Surface")
    mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat.CreateStaticFrictionAttr(1)
    mat.CreateDynamicFrictionAttr(1)
    mat.CreateRestitutionAttr(0)
    material.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    for prop in ("frictionCombineMode", "restitutionCombineMode"):
        material.GetPrim().CreateAttribute(
            "physxMaterial:" + prop, Sdf.ValueTypeNames.Token, custom=False
        ).Set("multiply")
    for prim in Usd.PrimRange(model):
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh.Define(sim, "/Table/" + prim.GetName())
            for key in ("points", "extent", "faceVertexCounts", "faceVertexIndices"):
                mesh.GetPrim().GetAttribute(key).Set(prim.GetAttribute(key).Get())
            mesh.CreateSubdivisionSchemeAttr("none")
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
            binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
            binding.Bind(material, materialPurpose="physics")


def cup_and_rack(sim):
    # Bake the asset-local transforms into the triangles so PhysX computes
    # inertia and convex decomposition from exactly the displayed surfaces.
    for path, model, x, mass in (
        ("/cup", "cup_forest_green", 125, 0.2),
        ("/rack", "cup_holder", -125, 1.0),
    ):
        root = xform(sim, path, (x, 470, TABLE))
        UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(False)
        physx(root, "ContactReport", "threshold", 0.0)
        rigid(root, mass)
        if path == "/rack":
            UsdGeom.Xformable(root).AddRotateZOp().Set(-90)
            UsdGeom.Xformable(root).AddScaleOp().Set(Gf.Vec3f(1.5))
        asset = Usd.Stage.Open(str(MODELS / (model + ".usdc")))
        cache = UsdGeom.XformCache()
        meshes = (p for p in asset.Traverse() if p.IsA(UsdGeom.Mesh))
        for i, prim in enumerate(meshes):
            number = 13 if path == "/cup" else 10 + 2 * i
            mesh = UsdGeom.Mesh.Define(sim, f"{path}/mesh{number}")
            transform = np.asarray(cache.GetLocalToWorldTransform(prim))
            points = np.asarray(prim.GetAttribute("points").Get())
            local = points @ transform[:3, :3] + transform[3, :3]
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local.astype("f")))
            mesh.CreateFaceVertexCountsAttr(prim.GetAttribute("faceVertexCounts").Get())
            mesh.CreateFaceVertexIndicesAttr(prim.GetAttribute("faceVertexIndices").Get())
            mesh.CreateSubdivisionSchemeAttr("none")
            part = mesh.GetPrim()
            UsdPhysics.CollisionAPI.Apply(part)
            approx = UsdPhysics.MeshCollisionAPI.Apply(part)
            approx.CreateApproximationAttr("convexDecomposition")
            if path == "/rack":
                part.AddAppliedSchema("PhysxConvexHullCollisionAPI")
            physx(part, "Collision", "contactOffset", 0.00025)
            physx(part, "Collision", "restOffset", 0.0)
            if path == "/cup":
                part.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
                part.CreateAttribute(
                    "physxConvexDecompositionCollision:shrinkWrap",
                    Sdf.ValueTypeNames.Bool,
                    custom=False,
                ).Set(True)


def trimmed_hull(view, sim, path, *parts):
    """Combine the visible trim with its parent solid in a single convex hull."""
    mesh = UsdGeom.Mesh.Define(sim, path)
    points, counts, indices = [], [], []
    parent = view.GetPrimAtPath("/World/Objects" + path).GetParent()
    for name in (mesh.GetPrim().GetName(), *parts):
        src = parent.GetChild(name)
        indices.extend(np.asarray(src.GetAttribute("faceVertexIndices").Get()) + len(points))
        counts.extend(src.GetAttribute("faceVertexCounts").Get())
        points.extend(src.GetAttribute("points").Get())
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(indices, dtype="i")))
    mesh.CreateSubdivisionSchemeAttr("none")
    collision(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")


def tea_lid(view, sim):
    pair = object_pair(view, sim, "lid", "/lid", (125, 470, 946), 0.032)
    for i, p in enumerate(pair):
        if not i:
            hull(p, "disc", [(46, -4), (48, -2), (48, 2), (46, 4)], OAK)
        else:
            trimmed_hull(view, sim, "/lid/disc", "band", "inlay_0", "inlay_1")
        hull(p, "stem", [(7, 4), (6, 20)], None if i else BRASS)
        handle = xform(p.GetStage(), str(p.GetPath()) + "/handle", (0, 0, 27))
        UsdGeom.Xformable(handle).AddRotateYOp().Set(90)
        if not i:
            solid(handle, "bar", [(7, -23), (9.2, -21), (9.2, 21), (7, 23)], JADE)
            for sign, name in ((-1, "left"), (1, "right")):
                z = 16 * sign
                solid(handle, name, [(9.3, z - 1), (9.3, z + 1)], BRASS)
            hull(p, "band", [(48.1, -1), (48.1, 1)], EDGE)
            for n, r in enumerate((37, 40)):
                surface(p, f"inlay_{n}", [ring(r, 4.1), ring(r - 1, 4.1)], EDGE, capped=False)
        else:
            trimmed_hull(view, sim, "/lid/handle/bar", "left", "right")


def ring(r, z):
    return [(r * cos(i * pi / 24), r * sin(i * pi / 24), z) for i in range(48)]


def tea_scoop(view, sim):
    pair = body(view, sim, "scoop", (221, 335, TABLE + 9.3), 0.019, 13)
    for i, p in enumerate(pair):
        if i:
            trimmed_hull(view, sim, "/scoop/shape/grip", "band_0", "band_1", "band_2")
        else:
            solid(p, "grip", [(7, -32), (9.2, -30), (9.2, 61), (7, 63)], JADE)
        solid(p, "stem", [(4, -59), (4, -32)], None if i else BRASS)
        bowl = xform(p.GetStage(), str(p.GetPath()) + "/bowl", (0, 0, -67))
        UsdGeom.Xformable(bowl).AddRotateYOp().Set(-90)
        if i:
            trimmed_hull(view, sim, "/scoop/shape/bowl/bowl")
        else:
            profile = [
                (10, -9.2),
                (13, -7),
                (15, -5),
                (17, 6),
                (16.5, 7),
                (15.5, 7),
                (13, -4),
                (9, -6.5),
            ]
            surface(bowl, "bowl", [ring(*pt) for pt in profile], BRASS)
            for n, z in enumerate((-27, 51, 56)):
                solid(p, f"band_{n}", [(9.25, z), (9.25, z + 2)], BRASS)


def tray(view, sim):
    pair = object_pair(view, sim, "tea_tray", "/tea_tray", (310, 619, TABLE + 0.1), 0.31)
    for name, center, size in [
        ("floor", (0, 0, 4), (216, 194, 8)),
        ("edge_a", (0, -94, 13), (216, 6, 16)),
        ("edge_b", (0, 94, 13), (216, 6, 16)),
        ("edge_c", (-105, 0, 13), (6, 182, 16)),
        ("edge_d", (105, 0, 13), (6, 182, 16)),
        ("partition", (0, 26, 12), (204, 6, 12)),
    ]:
        slab(pair[0], name, center, size, 2.9, CREAM if name == "floor" else JADE, 1)
        box(pair[1], name, center, size, None)
    surface(
        pair[0],
        "seat",
        [[(x, y - 34, z) for x, y, z in ring(r, 8.1)] for r in (54, 52)],
        BRASS,
        capped=False,
    )


def main():
    view, sim = layer(), layer()
    table(sim)
    cup_and_rack(sim)
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    mat = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    mat.CreateStaticFrictionAttr(1.0)
    mat.CreateDynamicFrictionAttr(0.86)
    mat.CreateRestitutionAttr(0)
    tea_lid(view, sim)
    tea_scoop(view, sim)
    tray(view, sim)
    view.GetRootLayer().Export(str(MODELS / "desk_cup.usdc"))
    sim.GetRootLayer().Export(str(MODELS / "desk_cup_physics.usdc"))


if __name__ == "__main__":
    main()
