"""Build the open case and a passive pair of spectacles from the display meshes."""

from math import radians

import numpy as np
from build_bun_weighing import BRASS, PAD, slab
from build_common import MODELS, layer, mm, physx, rigid, xform
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

CASE = (0, 344, 822.6)
FRAME = (0, 515, 849.6)
SCALE = 1.2
TILT = -9.0
ANGLES = {"body_8": 0.0, "leg2_6": 87.0, "leg1_7": -87.0}


def material(stage, name, static, dynamic):
    mat = UsdShade.Material.Define(stage, "/" + name)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static)
    api.CreateDynamicFrictionAttr(dynamic)
    api.CreateRestitutionAttr(0)
    return mat


def collider(parent, source, matrix, mat, shape="convexHull"):
    """Bake each mesh into its rigid body's coordinates, including the original scale."""
    geom = UsdGeom.Mesh.Define(
        parent.GetStage(), parent.GetPath().AppendChild(source.GetName())
    )
    mesh = UsdGeom.Mesh(source)
    xyz = np.array(mesh.GetPointsAttr().Get(), dtype=float)
    transform = np.asarray(matrix)
    points = xyz @ transform[:3, :3] + transform[3, :3]
    geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype("f")))
    geom.CreateFaceVertexCountsAttr(mesh.GetFaceVertexCountsAttr().Get())
    geom.CreateFaceVertexIndicesAttr(mesh.GetFaceVertexIndicesAttr().Get())
    geom.CreateSubdivisionSchemeAttr("none")
    prim = geom.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(shape)
    if shape == "convexDecomposition":
        # Tight hulls matter on the thin temples, particularly at the overlapping tips.
        prim.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
        for key, kind, value in (
            ("maxConvexHulls", Sdf.ValueTypeNames.Int, 128),
            ("hullVertexLimit", Sdf.ValueTypeNames.Int, 64),
            ("voxelResolution", Sdf.ValueTypeNames.Int, 4000000),
            ("errorPercentage", Sdf.ValueTypeNames.Float, 0.02),
            ("shrinkWrap", Sdf.ValueTypeNames.Bool, True),
        ):
            prim.CreateAttribute(
                "physxConvexDecompositionCollision:" + key, kind, False
            ).Set(value)
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")


def body(sim, path, center, mass):
    prim = xform(sim, path, center)
    rigid(prim, mass)
    rb = UsdPhysics.RigidBodyAPI(prim)
    rb.CreateRigidBodyEnabledAttr(True)
    rb.CreateKinematicEnabledAttr(False)
    physx(prim, "ContactReport", "threshold", 0.0)
    return prim


def spectacles(display, sim):
    acetate = material(sim, "Acetate", 0.4, 0.3)
    lenses = material(sim, "Lenses", 0.4, 0.3)
    src = Usd.Stage.Open(str(MODELS / "glasses.usdc"))
    base = src.GetPrimAtPath("/root/body_8").GetAttribute("xformOp:translate").Get()
    origin = mm(FRAME) - base * SCALE
    root = UsdGeom.Xform.Define(display, "/World/Objects/object_0_glasses")
    root.AddTranslateOp().Set(origin)
    root.AddScaleOp().Set(Gf.Vec3f(SCALE))
    model = display.OverridePrim(root.GetPath().AppendChild("Model"))

    # The shared asset's transmissive shader can composite the lenses over
    # fingers in front of them in RTX Real-Time. Use dark, depth-tested lenses.
    tint = UsdShade.Material.Define(display, "/World/SmokedLenses")
    shader = UsdShade.Shader.Define(display, "/World/SmokedLenses/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        (0.015, 0.032, 0.045)
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.18)
    tint.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    lens = display.OverridePrim(model.GetPath().AppendPath("body_8/glass/glass"))
    UsdShade.MaterialBindingAPI.Apply(lens).Bind(tint)

    UsdGeom.Xform.Define(sim, "/glasses")
    cache = UsdGeom.XformCache()
    tilt = Gf.Rotation(Gf.Vec3d.XAxis(), TILT)
    for name, angle in ANGLES.items():
        source = src.GetPrimAtPath("/root/" + name)
        local = source.GetAttribute("xformOp:translate").Get()
        offset = (local - base) * SCALE
        center = mm(FRAME) + tilt.TransformDir(offset)
        rot = Gf.Rotation(Gf.Vec3d.ZAxis(), angle) * tilt
        angles = Gf.Vec3f(
            *reversed(
                rot.Decompose(Gf.Vec3d.ZAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.XAxis())
            )
        )
        part = display.OverridePrim(model.GetPath().AppendChild(name))
        part.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3).Set(
            (center - origin) / SCALE
        )
        part.CreateAttribute("xformOp:rotateXYZ", Sdf.ValueTypeNames.Float3).Set(angles)
        link = body(
            sim, "/glasses/" + name, center * 1000, 0.033 if not angle else 0.0049
        )
        UsdGeom.Xformable(link).AddRotateXYZOp().Set(angles)
        for p in Usd.PrimRange(source):
            if p.IsA(UsdGeom.Mesh):
                matrix = cache.ComputeRelativeTransform(p, source)[
                    0
                ] * Gf.Matrix4d().SetScale(SCALE)
                mat = lenses if p.GetName() == "glass" else acetate
                collider(link, p, matrix, mat, "convexDecomposition")
        if not angle:
            UsdPhysics.ArticulationRootAPI.Apply(link)
            link.AddAppliedSchema("PhysxArticulationAPI")
            link.CreateAttribute(
                "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool
            ).Set(True)
            physx(link, "Articulation", "sleepThreshold", 0.0)
            continue
        joint = UsdPhysics.RevoluteJoint.Define(
            sim, link.GetPath().AppendChild("Hinge_" + name)
        )
        joint.CreateBody0Rel().SetTargets(["/glasses/body_8"])
        joint.CreateBody1Rel().SetTargets([link.GetPath()])
        joint.CreateLocalPos0Attr(Gf.Vec3f(offset))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateAxisAttr("Z")
        joint.CreateLowerLimitAttr(0 if angle > 0 else -90)
        joint.CreateUpperLimitAttr(90 if angle > 0 else 0)
        joint.GetPrim().AddAppliedSchema("PhysicsJointStateAPI:angular")
        joint.GetPrim().CreateAttribute(
            "state:angular:physics:position", Sdf.ValueTypeNames.Float
        ).Set(angle)
        physx(joint.GetPrim(), "Joint", "jointFriction", 0.003)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateTargetVelocityAttr(0.0)
        drive.CreateDampingAttr(radians(0.00025))


def main():
    display, sim = layer(), layer()
    display.SetDefaultPrim(UsdGeom.Xform.Define(display, "/World").GetPrim())
    UsdGeom.Xform.Define(display, "/World/Objects")
    table = xform(sim, "/Table", (0, 0, 0))
    UsdPhysics.RigidBodyAPI.Apply(table).CreateKinematicEnabledAttr(True)
    physx(table, "ContactReport", "threshold", 0.0)
    desk = material(sim, "Surface", 1.0, 1.0)
    studio = Usd.Stage.Open(str(MODELS / "studio.usdc"))
    cache = UsdGeom.XformCache()
    for p in Usd.PrimRange(studio.GetPrimAtPath("/World/Table")):
        if p.IsA(UsdGeom.Mesh):
            collider(table, p, cache.GetLocalToWorldTransform(p), desk)

    felt = material(sim, "Felt", 0.8, 0.7)
    case = xform(display, "/World/Case", CASE)
    UsdGeom.Xformable(case).AddOrientOp().Set(Gf.Quatf(1))
    base = body(sim, "/Case", CASE, 0.155)
    for key, center, size, radius, color, bevel in (
        ("shell", (0, 0, 1), (210, 112, 2), 9, PAD, 0.7),
        ("lining", (0, 0, 2.5), (203, 105, 1), 7, (0.125, 0.315, 0.274), 0.35),
        ("left", (-103, 0, 7), (4, 104, 12), 1.9, PAD, 0.7),
        ("front", (0, -54, 7), (208, 4, 12), 1.9, PAD, 0.7),
        ("right", (103, 0, 7), (4, 104, 12), 1.9, PAD, 0.7),
        ("back", (0, 54, 7), (208, 4, 12), 1.9, PAD, 0.7),
        ("catch", (0, -56, 7), (31, 3, 10), 1.4, BRASS, 0.6),
    ):
        mesh = slab(case, key, center, size, radius, color, bevel)
        collider(base, mesh.GetPrim(), Gf.Matrix4d(1), felt)
    spectacles(display, sim)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(display.GetRootLayer())
    model = out.GetPrimAtPath("/World/Objects/object_0_glasses/Model")
    model.referenceList.prependedItems = [Sdf.Reference("./glasses.usdc")]
    out.Export(str(MODELS / "desk_glasses.usdc"))
    sim.GetRootLayer().Export(str(MODELS / "desk_glasses_physics.usdc"))


if __name__ == "__main__":
    main()
